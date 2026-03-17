/**
 * ui.js — UI Controller & Canvas Renderer for Grid War
 * =====================================================
 * Provides the visual layer: canvas-based game board rendering,
 * Chart.js metric charts (exploitability, win rate, entropy),
 * and a UIController that wires buttons, keyboard shortcuts,
 * and training callbacks together.
 *
 * Depends on: game-engine.js, algorithms.js, self-play.js, Chart.js
 * Attaches to: window.GridWar
 */

(function () {
  'use strict';

  const GW = window.GridWar || (window.GridWar = {});

  // ---------------------------------------------------------------------------
  // Color Palette
  // ---------------------------------------------------------------------------

  const COLORS = {
    background:    '#0a0a0f',
    panel:         '#12121a',
    empty:         '#1a1a2e',
    agent1:        '#4a9eff',
    agent2:        '#ff4a6a',
    wall1:         '#2a5a9f',
    wall2:         '#9f2a3a',
    territory1:    '#1a3a5f',
    territory2:    '#5f1a2a',
    gridLine:      '#2a2a3e',
    validMove:     '#00cc88',
    gold:          '#ffd700',
    green:         '#00cc88',
    textMuted:     '#8888a0',
    textBright:    '#e0e0f0',
  };

  // Map cell channel values (from game-engine) to fill colors
  const CELL_COLORS = [];
  CELL_COLORS[GW.CH_EMPTY]  = COLORS.empty;
  CELL_COLORS[GW.CH_AGENT1] = COLORS.agent1;
  CELL_COLORS[GW.CH_AGENT2] = COLORS.agent2;
  CELL_COLORS[GW.CH_WALL1]  = COLORS.wall1;
  CELL_COLORS[GW.CH_WALL2]  = COLORS.wall2;

  // Action direction vectors — matches game-engine DIRECTIONS [dy, dx]
  const DIR = [
    [-1, 0],  // UP
    [1, 0],   // DOWN
    [0, -1],  // LEFT
    [0, 1],   // RIGHT
  ];

  // Arrow unicode for action display
  const ACTION_ARROWS = [
    '\u2191', // UP
    '\u2193', // DOWN
    '\u2190', // LEFT
    '\u2192', // RIGHT
    '\u21D1', // WALL_UP
    '\u21D3', // WALL_DOWN
    '\u21D0', // WALL_LEFT
    '\u21D2', // WALL_RIGHT
    '\u25CE', // CLAIM
  ];

  // ---------------------------------------------------------------------------
  // GameRenderer — Canvas rendering of the Grid War board
  // ---------------------------------------------------------------------------

  class GameRenderer {
    /**
     * @param {string} canvasId  DOM id of the canvas element
     */
    constructor(canvasId) {
      canvasId = canvasId || 'game-canvas';
      this.canvas = document.getElementById(canvasId);
      if (!this.canvas) {
        // Create a fallback canvas if not found
        this.canvas = document.createElement('canvas');
        this.canvas.id = canvasId;
        this.canvas.width = 500;
        this.canvas.height = 500;
      }
      this.ctx = this.canvas.getContext('2d');
      this.gridSize = 10;
      this.cellSize = this.canvas.width / this.gridSize;
      this.cellGap = 2;

      // Animation state
      this._recentMoves = [];       // {row, col, playerId, time}
      this._animationFrame = null;
      this._lastRenderState = null;
    }

    /**
     * Render a complete game state to the canvas.
     *
     * @param {Object} gameState  From GridWarGame.getState()
     *   - grid: flat array (row-major), gridSize, player1Pos, player2Pos,
     *     turn, maxTurns, territories
     */
    render(gameState) {
      if (!gameState) return;

      const ctx = this.ctx;
      const size = gameState.gridSize || this.gridSize;
      this.gridSize = size;
      this.cellSize = this.canvas.width / size;

      const cs = this.cellSize;
      const gap = this.cellGap;
      const r = Math.max(2, cs * 0.1); // corner radius

      // Clear
      ctx.fillStyle = COLORS.background;
      ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

      // Territory overlay data
      const territories = gameState.territories || {};

      // --- Draw cells ---
      for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
          const cellValue = gameState.grid[row * size + col];
          const x = col * cs + gap;
          const y = row * cs + gap;
          const w = cs - gap * 2;
          const h = cs - gap * 2;

          // Base cell color
          let fillColor = CELL_COLORS[cellValue] || COLORS.empty;

          ctx.fillStyle = fillColor;
          this._roundRect(ctx, x, y, w, h, r);
          ctx.fill();
        }
      }

      // --- Territory overlay (semi-transparent claimed regions) ---
      // Recompute which empty cells are claimed by running a simple check:
      // If territories.claimed1 > 0 or claimed2 > 0, we highlight enclosed empties.
      // For efficiency, we re-use the territory data from gameState if available,
      // otherwise skip the overlay.
      this._drawTerritoryOverlay(ctx, gameState);

      // --- Grid lines ---
      ctx.strokeStyle = COLORS.gridLine;
      ctx.lineWidth = 1;
      for (let i = 0; i <= size; i++) {
        ctx.beginPath();
        ctx.moveTo(i * cs, 0);
        ctx.lineTo(i * cs, size * cs);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(0, i * cs);
        ctx.lineTo(size * cs, i * cs);
        ctx.stroke();
      }

      // --- Agent glow effects ---
      this._drawAgentGlow(ctx, gameState.player1Pos, COLORS.agent1);
      this._drawAgentGlow(ctx, gameState.player2Pos, COLORS.agent2);

      // --- Animate recent moves ---
      this._processAnimations(ctx);

      // Store for hit testing
      this._lastRenderState = gameState;
    }

    /**
     * Draw a subtle glow effect behind an agent position.
     * Simulates a box-shadow-like radial glow on canvas.
     */
    _drawAgentGlow(ctx, pos, color) {
      if (!pos) return;
      const cs = this.cellSize;
      const cx = pos.x * cs + cs / 2;
      const cy = pos.y * cs + cs / 2;
      const glowRadius = cs * 1.2;

      const gradient = ctx.createRadialGradient(cx, cy, cs * 0.2, cx, cy, glowRadius);
      gradient.addColorStop(0, color + '60'); // 37% opacity at center
      gradient.addColorStop(0.5, color + '20');
      gradient.addColorStop(1, 'transparent');

      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(cx, cy, glowRadius, 0, Math.PI * 2);
      ctx.fill();
    }

    /**
     * Draw territory overlay: semi-transparent fill over empty cells that
     * are enclosed by a single player's walls/agent.
     *
     * We approximate this by checking each empty cell: if the territory
     * data indicates claimed regions, we do a lightweight flood check.
     * For real-time rendering we keep it simple: any empty cell adjacent
     * only to one player's walls gets a faint tint.
     */
    _drawTerritoryOverlay(ctx, gameState) {
      const size = gameState.gridSize;
      const grid = gameState.grid;
      const cs = this.cellSize;
      const gap = this.cellGap;
      const r = Math.max(2, cs * 0.1);

      // Simple heuristic: if a cell is empty and ALL non-empty 4-neighbors
      // belong to a single player, tint it. This is a visual approximation
      // (the real territory calculation uses flood fill in game-engine).
      for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
          const cell = grid[row * size + col];
          if (cell !== GW.CH_EMPTY) continue;

          let seenP1 = false;
          let seenP2 = false;

          for (let d = 0; d < 4; d++) {
            const nr = row + DIR[d][0];
            const nc = col + DIR[d][1];
            if (nr < 0 || nr >= size || nc < 0 || nc >= size) continue;
            const neighbor = grid[nr * size + nc];
            if (neighbor === GW.CH_AGENT1 || neighbor === GW.CH_WALL1) seenP1 = true;
            if (neighbor === GW.CH_AGENT2 || neighbor === GW.CH_WALL2) seenP2 = true;
          }

          if (seenP1 && !seenP2) {
            ctx.fillStyle = COLORS.territory1 + '80';
            this._roundRect(ctx, col * cs + gap, row * cs + gap, cs - gap * 2, cs - gap * 2, r);
            ctx.fill();
          } else if (seenP2 && !seenP1) {
            ctx.fillStyle = COLORS.territory2 + '80';
            this._roundRect(ctx, col * cs + gap, row * cs + gap, cs - gap * 2, cs - gap * 2, r);
            ctx.fill();
          }
        }
      }
    }

    /**
     * Overlay: show action probabilities as colored arrows from agent position.
     * Arrow opacity is proportional to probability.
     *
     * @param {Float64Array} policy     Probability distribution over 9 actions
     * @param {number}       playerId   1 or 2
     */
    renderHeatmap(policy, playerId) {
      if (!policy || !this._lastRenderState) return;

      const ctx = this.ctx;
      const state = this._lastRenderState;
      const pos = playerId === 1 ? state.player1Pos : state.player2Pos;
      const color = playerId === 1 ? COLORS.agent1 : COLORS.agent2;
      const cs = this.cellSize;
      const cx = pos.x * cs + cs / 2;
      const cy = pos.y * cs + cs / 2;

      for (let a = 0; a < policy.length; a++) {
        const prob = policy[a];
        if (prob < 0.01) continue;

        const alpha = Math.max(0.15, Math.min(1.0, prob));
        ctx.globalAlpha = alpha;

        if (a < 4) {
          // Movement actions: draw arrow from agent position
          const dy = DIR[a][0];
          const dx = DIR[a][1];
          const tx = cx + dx * cs * 0.8;
          const ty = cy + dy * cs * 0.8;

          this._drawArrow(ctx, cx, cy, tx, ty, color, 3);
        } else if (a < 8) {
          // Wall placement actions: draw dashed arrow
          const d = a - 4;
          const dy = DIR[d][0];
          const dx = DIR[d][1];
          const tx = cx + dx * cs * 0.8;
          const ty = cy + dy * cs * 0.8;

          ctx.setLineDash([4, 4]);
          this._drawArrow(ctx, cx, cy, tx, ty, color, 2);
          ctx.setLineDash([]);
        } else {
          // CLAIM: draw a pulsing circle at agent position
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, cs * 0.35, 0, Math.PI * 2);
          ctx.stroke();
        }

        // Draw probability label
        ctx.fillStyle = COLORS.textBright;
        ctx.font = `${Math.round(cs * 0.22)}px monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';

        if (a < 8) {
          const d = a < 4 ? a : a - 4;
          const lx = cx + DIR[d][1] * cs * 0.5;
          const ly = cy + DIR[d][0] * cs * 0.5;
          ctx.fillText((prob * 100).toFixed(0) + '%', lx, ly);
        }
      }

      ctx.globalAlpha = 1.0;
    }

    /**
     * Highlight the cell targeted by an action with a brief expand/shrink animation.
     *
     * @param {number} action    Action index (0-8)
     * @param {number} playerId  1 or 2
     */
    renderMoveHighlight(action, playerId) {
      if (!this._lastRenderState) return;

      const state = this._lastRenderState;
      const pos = playerId === 1 ? state.player1Pos : state.player2Pos;
      const color = playerId === 1 ? COLORS.agent1 : COLORS.agent2;

      let targetRow = pos.y;
      let targetCol = pos.x;

      if (action < 4) {
        targetRow += DIR[action][0];
        targetCol += DIR[action][1];
      } else if (action < 8) {
        const d = action - 4;
        targetRow += DIR[d][0];
        targetCol += DIR[d][1];
      }
      // CLAIM (action 8) highlights the agent's own cell

      this._recentMoves.push({
        row: targetRow,
        col: targetCol,
        color: color,
        time: performance.now(),
        duration: 400,
      });

      this._startAnimation();
    }

    /**
     * In human play mode, show green outlines on cells the player can move to.
     *
     * @param {Array<boolean>} validMask  Length-9 boolean mask of valid actions
     * @param {{x: number, y: number}} playerPos  Player position
     */
    highlightValidMoves(validMask, playerPos) {
      if (!validMask || !playerPos) return;

      const ctx = this.ctx;
      const cs = this.cellSize;
      const gap = this.cellGap;
      const r = Math.max(2, cs * 0.1);
      const size = this.gridSize;

      ctx.strokeStyle = COLORS.validMove;
      ctx.lineWidth = 2.5;
      ctx.setLineDash([6, 3]);

      for (let a = 0; a < validMask.length; a++) {
        if (!validMask[a]) continue;

        let tr = playerPos.y;
        let tc = playerPos.x;

        if (a < 4) {
          tr += DIR[a][0];
          tc += DIR[a][1];
        } else if (a < 8) {
          const d = a - 4;
          tr += DIR[d][0];
          tc += DIR[d][1];
        } else {
          // CLAIM: outline the agent's own cell
          tr = playerPos.y;
          tc = playerPos.x;
        }

        if (tr < 0 || tr >= size || tc < 0 || tc >= size) continue;

        const x = tc * cs + gap;
        const y = tr * cs + gap;
        const w = cs - gap * 2;
        const h = cs - gap * 2;

        this._roundRect(ctx, x, y, w, h, r);
        ctx.stroke();
      }

      ctx.setLineDash([]);
    }

    /**
     * Convert canvas pixel coordinates to grid [row, col].
     *
     * @param {number} px  Canvas x coordinate
     * @param {number} py  Canvas y coordinate
     * @returns {[number, number]} [row, col]
     */
    cellFromPixel(px, py) {
      const col = Math.floor(px / this.cellSize);
      const row = Math.floor(py / this.cellSize);
      return [row, col];
    }

    // -- Internal helpers -------------------------------------------------------

    /**
     * Draw a rounded rectangle path (does not stroke or fill).
     */
    _roundRect(ctx, x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + w - r, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + r);
      ctx.lineTo(x + w, y + h - r);
      ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      ctx.lineTo(x + r, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - r);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.closePath();
    }

    /**
     * Draw an arrow line from (x1,y1) to (x2,y2).
     */
    _drawArrow(ctx, x1, y1, x2, y2, color, lineWidth) {
      const headLen = 8;
      const angle = Math.atan2(y2 - y1, x2 - x1);

      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      // Arrowhead
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(
        x2 - headLen * Math.cos(angle - Math.PI / 6),
        y2 - headLen * Math.sin(angle - Math.PI / 6)
      );
      ctx.lineTo(
        x2 - headLen * Math.cos(angle + Math.PI / 6),
        y2 - headLen * Math.sin(angle + Math.PI / 6)
      );
      ctx.closePath();
      ctx.fill();
    }

    /**
     * Start the animation loop if not already running.
     */
    _startAnimation() {
      if (this._animationFrame) return;
      const tick = () => {
        this._processAnimations(this.ctx);
        if (this._recentMoves.length > 0) {
          this._animationFrame = requestAnimationFrame(tick);
        } else {
          this._animationFrame = null;
        }
      };
      this._animationFrame = requestAnimationFrame(tick);
    }

    /**
     * Process pending move highlight animations.
     * Each animation is a brief expanding ring that fades out.
     */
    _processAnimations(ctx) {
      const now = performance.now();
      const cs = this.cellSize;

      this._recentMoves = this._recentMoves.filter(move => {
        const elapsed = now - move.time;
        if (elapsed > move.duration) return false;

        const progress = elapsed / move.duration;
        const scale = 0.5 + 0.5 * Math.sin(progress * Math.PI); // expand then shrink
        const alpha = 1.0 - progress;

        const cx = move.col * cs + cs / 2;
        const cy = move.row * cs + cs / 2;
        const radius = cs * 0.4 * (0.8 + scale * 0.4);

        ctx.globalAlpha = alpha * 0.6;
        ctx.strokeStyle = move.color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.stroke();

        ctx.globalAlpha = 1.0;
        return true;
      });
    }

    /**
     * Render an empty board (no game state).
     */
    renderEmpty() {
      const ctx = this.ctx;
      const size = this.gridSize;
      const cs = this.cellSize;
      const gap = this.cellGap;
      const r = Math.max(2, cs * 0.1);

      ctx.fillStyle = COLORS.background;
      ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

      for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
          ctx.fillStyle = COLORS.empty;
          this._roundRect(ctx, col * cs + gap, row * cs + gap, cs - gap * 2, cs - gap * 2, r);
          ctx.fill();
        }
      }

      // Grid lines
      ctx.strokeStyle = COLORS.gridLine;
      ctx.lineWidth = 1;
      for (let i = 0; i <= size; i++) {
        ctx.beginPath();
        ctx.moveTo(i * cs, 0);
        ctx.lineTo(i * cs, size * cs);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(0, i * cs);
        ctx.lineTo(size * cs, i * cs);
        ctx.stroke();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // ChartManager — Chart.js charts with dark theme
  // ---------------------------------------------------------------------------

  class ChartManager {
    constructor() {
      this.charts = {};
      this._lastData = {};

      // Apply dark theme defaults (Chart.js v4)
      if (typeof Chart !== 'undefined' && Chart.defaults) {
        try {
          Chart.defaults.color = COLORS.textMuted;
          Chart.defaults.borderColor = COLORS.gridLine;
          if (Chart.defaults.font) {
            Chart.defaults.font.family = "'JetBrains Mono', 'Fira Code', monospace";
          }
        } catch (e) {
          // Chart.js defaults structure may vary by version — non-fatal
        }
      }
    }

    /**
     * Initialize the exploitability chart.
     * Single gold line with gradient fill, annotation at y=0 for Nash.
     *
     * @param {string} canvasId  DOM id of the chart canvas
     */
    initExploitabilityChart(canvasId) {
      canvasId = canvasId || 'chart-exploitability';
      const el = document.getElementById(canvasId);
      if (!el) return;

      const ctx = el.getContext('2d');

      // Create gradient fill
      const gradient = ctx.createLinearGradient(0, 0, 0, el.height);
      gradient.addColorStop(0, COLORS.gold + '40');
      gradient.addColorStop(1, COLORS.gold + '05');

      this.charts.exploitability = new Chart(ctx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [{
            label: 'Exploitability',
            data: [],
            borderColor: COLORS.gold,
            backgroundColor: gradient,
            borderWidth: 2,
            tension: 0.3,
            fill: true,
            pointRadius: 2,
            pointHoverRadius: 4,
          }],
        },
        options: this._baseOptions({
          scales: {
            x: {
              title: { display: true, text: 'Generation', color: COLORS.textMuted },
              grid: { color: COLORS.gridLine + '40' },
              ticks: { color: COLORS.textMuted, maxTicksLimit: 10 },
            },
            y: {
              title: { display: true, text: 'Exploitability', color: COLORS.textMuted },
              min: 0,
              max: 1,
              grid: { color: COLORS.gridLine + '40' },
              ticks: { color: COLORS.textMuted },
            },
          },
          plugins: {
            annotation: {
              annotations: {
                nashLine: {
                  type: 'line',
                  yMin: 0,
                  yMax: 0,
                  borderColor: COLORS.green + '80',
                  borderWidth: 1,
                  borderDash: [6, 4],
                  label: {
                    display: true,
                    content: 'Nash Equilibrium',
                    position: 'end',
                    color: COLORS.green,
                    font: { size: 10 },
                    backgroundColor: 'transparent',
                  },
                },
              },
            },
          },
        }),
      });
    }

    /**
     * Initialize the win rate chart.
     * Two lines: "Average Iterate" converging to 0.5, "Last Iterate" oscillating.
     *
     * @param {string} canvasId  DOM id of the chart canvas
     */
    initWinRateChart(canvasId) {
      canvasId = canvasId || 'chart-winrate';
      const el = document.getElementById(canvasId);
      if (!el) return;

      const ctx = el.getContext('2d');

      this.charts.winRate = new Chart(ctx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [
            {
              label: 'Average Iterate',
              data: [],
              borderColor: COLORS.agent1,
              borderWidth: 2,
              tension: 0.3,
              pointRadius: 0,
              pointHoverRadius: 3,
            },
            {
              label: 'Last Iterate',
              data: [],
              borderColor: COLORS.agent2,
              borderWidth: 1.5,
              borderDash: [4, 4],
              tension: 0.3,
              pointRadius: 0,
              pointHoverRadius: 3,
            },
          ],
        },
        options: this._baseOptions({
          scales: {
            x: {
              title: { display: true, text: 'Generation', color: COLORS.textMuted },
              grid: { color: COLORS.gridLine + '40' },
              ticks: { color: COLORS.textMuted, maxTicksLimit: 10 },
            },
            y: {
              title: { display: true, text: 'Win Rate', color: COLORS.textMuted },
              min: 0,
              max: 1,
              grid: { color: COLORS.gridLine + '40' },
              ticks: { color: COLORS.textMuted },
            },
          },
          plugins: {
            annotation: {
              annotations: {
                fairLine: {
                  type: 'line',
                  yMin: 0.5,
                  yMax: 0.5,
                  borderColor: COLORS.textMuted + '60',
                  borderWidth: 1,
                  borderDash: [4, 4],
                  label: {
                    display: true,
                    content: '50%',
                    position: 'start',
                    color: COLORS.textMuted,
                    font: { size: 10 },
                    backgroundColor: 'transparent',
                  },
                },
              },
            },
          },
        }),
      });
    }

    /**
     * Initialize the entropy chart.
     * Single green line showing strategy entropy over time.
     *
     * @param {string} canvasId  DOM id of the chart canvas
     */
    initEntropyChart(canvasId) {
      canvasId = canvasId || 'chart-entropy';
      const el = document.getElementById(canvasId);
      if (!el) return;

      const ctx = el.getContext('2d');

      const gradient = ctx.createLinearGradient(0, 0, 0, el.height);
      gradient.addColorStop(0, COLORS.green + '30');
      gradient.addColorStop(1, COLORS.green + '05');

      this.charts.entropy = new Chart(ctx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [{
            label: 'Strategy Entropy',
            data: [],
            borderColor: COLORS.green,
            backgroundColor: gradient,
            borderWidth: 2,
            tension: 0.3,
            fill: true,
            pointRadius: 0,
            pointHoverRadius: 3,
          }],
        },
        options: this._baseOptions({
          scales: {
            x: {
              title: { display: true, text: 'Generation', color: COLORS.textMuted },
              grid: { color: COLORS.gridLine + '40' },
              ticks: { color: COLORS.textMuted, maxTicksLimit: 10 },
            },
            y: {
              title: { display: true, text: 'Entropy (bits)', color: COLORS.textMuted },
              min: 0,
              max: 3.5,
              grid: { color: COLORS.gridLine + '40' },
              ticks: { color: COLORS.textMuted },
            },
          },
        }),
      });
    }

    /**
     * Update all charts with new data.
     * Called every N generations with fresh data points.
     * Efficiently pushes new data and trims to 500 points max.
     *
     * @param {Object} chartData  From MetricsTracker.getChartData()
     */
    updateCharts(chartData) {
      if (!chartData) return;

      const MAX_POINTS = 500;

      // --- Exploitability ---
      if (chartData.exploitability && this.charts.exploitability) {
        const chart = this.charts.exploitability;
        const src = chartData.exploitability;
        const labels = src.labels || [];
        const data = src.datasets && src.datasets[0] ? src.datasets[0].data : [];

        // Only update if data changed
        if (data.length !== this._lastData.exploitabilityLen) {
          chart.data.labels = this._trimArray(labels, MAX_POINTS);
          chart.data.datasets[0].data = this._trimArray(data, MAX_POINTS);
          chart.update('none'); // 'none' mode skips animations for performance
          this._lastData.exploitabilityLen = data.length;
        }
      }

      // --- Win Rate ---
      if (chartData.winRates && this.charts.winRate) {
        const chart = this.charts.winRate;
        const src = chartData.winRates;
        const labels = src.labels || [];
        const avgData = src.datasets && src.datasets[2] ? src.datasets[2].data : [];
        const lastData = src.datasets && src.datasets[1] ? src.datasets[1].data : [];

        if (avgData.length !== this._lastData.winRateLen) {
          chart.data.labels = this._trimArray(labels, MAX_POINTS);
          chart.data.datasets[0].data = this._trimArray(avgData, MAX_POINTS);
          chart.data.datasets[1].data = this._trimArray(lastData, MAX_POINTS);
          chart.update('none');
          this._lastData.winRateLen = avgData.length;
        }
      }

      // --- Entropy ---
      if (chartData.entropy && this.charts.entropy) {
        const chart = this.charts.entropy;
        const src = chartData.entropy;
        const labels = src.labels || [];
        const data = src.datasets && src.datasets[0] ? src.datasets[0].data : [];

        if (data.length !== this._lastData.entropyLen) {
          chart.data.labels = this._trimArray(labels, MAX_POINTS);
          chart.data.datasets[0].data = this._trimArray(data, MAX_POINTS);
          chart.update('none');
          this._lastData.entropyLen = data.length;
        }
      }
    }

    /**
     * Update the algorithm race progress bars in the DOM.
     *
     * @param {Object} raceData  { FP: {exploitability, generation}, RM: {...}, CFR: {...} }
     */
    updateRaceDisplay(raceData) {
      if (!raceData) return;

      const algoMap = {
        'FICTITIOUS_PLAY': { label: 'Fictitious Play', abbr: 'FP', color: '#f59e0b' },
        'REGRET_MATCHING': { label: 'Regret Matching', abbr: 'RM', color: COLORS.agent1 },
        'LINEAR_CFR':      { label: 'Linear CFR',      abbr: 'CFR', color: COLORS.green },
      };

      for (const [key, info] of Object.entries(algoMap)) {
        const data = raceData[key];
        if (!data) continue;

        // Update progress bar width (exploitability inverted: lower = better)
        const barEl = document.getElementById('race-bar-' + info.abbr);
        if (barEl) {
          // Map exploitability [0, 1] -> bar width [100%, 0%]
          const exp = data.exploitability != null ? data.exploitability : 1;
          const width = Math.max(5, (1 - Math.abs(exp)) * 100);
          barEl.style.width = width + '%';
          barEl.style.backgroundColor = info.color;
        }

        // Update label text
        const labelEl = document.getElementById('race-label-' + info.abbr);
        if (labelEl) {
          const exp = data.exploitability != null ? data.exploitability.toFixed(4) : 'N/A';
          labelEl.textContent = info.label + ' - Gen ' + (data.generation || 0) + ' | Exp: ' + exp;
        }
      }
    }

    /**
     * Destroy all Chart.js instances and release memory.
     */
    destroy() {
      for (const key of Object.keys(this.charts)) {
        if (this.charts[key]) {
          this.charts[key].destroy();
          this.charts[key] = null;
        }
      }
      this.charts = {};
      this._lastData = {};
    }

    // -- Internal helpers -------------------------------------------------------

    /**
     * Base Chart.js options shared by all charts.
     */
    _baseOptions(overrides) {
      const base = {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: {
          mode: 'index',
          intersect: false,
        },
        plugins: {
          legend: {
            labels: {
              color: COLORS.textMuted,
              font: { size: 11 },
              usePointStyle: true,
              pointStyleWidth: 8,
            },
          },
          tooltip: {
            backgroundColor: COLORS.panel + 'ee',
            titleColor: COLORS.textBright,
            bodyColor: COLORS.textMuted,
            borderColor: COLORS.gridLine,
            borderWidth: 1,
          },
        },
      };

      return this._deepMerge(base, overrides || {});
    }

    /**
     * Trim an array to the last `max` elements.
     */
    _trimArray(arr, max) {
      if (!arr) return [];
      if (arr.length <= max) return arr.slice();
      return arr.slice(arr.length - max);
    }

    /**
     * Simple deep merge of two plain objects.
     */
    _deepMerge(target, source) {
      const result = Object.assign({}, target);
      for (const key of Object.keys(source)) {
        if (
          source[key] &&
          typeof source[key] === 'object' &&
          !Array.isArray(source[key]) &&
          target[key] &&
          typeof target[key] === 'object' &&
          !Array.isArray(target[key])
        ) {
          result[key] = this._deepMerge(target[key], source[key]);
        } else {
          result[key] = source[key];
        }
      }
      return result;
    }
  }

  // ---------------------------------------------------------------------------
  // UIController — Wires everything together
  // ---------------------------------------------------------------------------

  class UIController {
    constructor() {
      this.renderer = new GameRenderer();
      this.charts = null; // initialized in init() after DOM is ready
      this.controller = GW.controller; // TrainingController singleton from self-play.js
      this.mode = 'idle';
      this.selectedAlgorithm = 'LINEAR_CFR';
    }

    /**
     * Initialize the UI: bind event handlers, set up charts, render empty board.
     * Called once on DOMContentLoaded.
     */
    init() {
      // --- Charts (must be after Chart.js is loaded) ---
      this.charts = new ChartManager();
      if (this.charts) {
        this.charts.initExploitabilityChart('chart-exploitability');
        this.charts.initWinRateChart('chart-winrate');
        this.charts.initEntropyChart('chart-entropy');
      }

      // --- Render empty board ---
      this.renderer.renderEmpty();

      // --- Button bindings ---
      this._bindButton('btn-train',  () => this.onTrainClick());
      this._bindButton('btn-pause',  () => this.onPauseClick());
      this._bindButton('btn-stop',   () => this.onStopClick());
      this._bindButton('btn-tests',  () => this.onTestClick());
      this._bindButton('btn-play',   () => this.onPlayClick());
      this._bindButton('btn-race',   () => this.onRaceClick());

      // Close overlay buttons
      this._bindButton('test-panel-close', () => this.hideTestPanel());
      this._bindButton('human-panel-close', () => {
        const p = document.getElementById('human-panel');
        if (p) p.hidden = true;
      });
      this._bindButton('analysis-panel-close', () => {
        const p = document.getElementById('analysis-panel');
        if (p) p.hidden = true;
      });

      // --- Algorithm selector ---
      const algoSelect = document.getElementById('algo-select');
      if (algoSelect) {
        algoSelect.value = this.selectedAlgorithm;
        algoSelect.addEventListener('change', (e) => {
          this.selectAlgorithm(e.target.value);
        });
      }

      // Also support pill-style algorithm selector buttons (data-algo)
      const algoButtons = document.querySelectorAll('[data-algo]');
      const ALGO_MAP = { 'fp': 'FICTITIOUS_PLAY', 'rm': 'REGRET_MATCHING', 'cfr': 'LINEAR_CFR' };
      algoButtons.forEach(btn => {
        btn.addEventListener('click', () => {
          const algo = ALGO_MAP[btn.dataset.algo] || btn.dataset.algo;
          this.selectAlgorithm(algo);
          algoButtons.forEach(b => { b.classList.remove('active'); b.setAttribute('aria-checked', 'false'); });
          btn.classList.add('active');
          btn.setAttribute('aria-checked', 'true');
        });
      });

      // --- Speed slider ---
      const speedSlider = document.getElementById('speed');
      if (speedSlider) {
        speedSlider.addEventListener('input', (e) => {
          const speed = parseInt(e.target.value, 10);
          this.controller.setSpeed(speed);
          const label = document.getElementById('speed-value');
          if (label) label.textContent = speed;
        });
      }

      // --- Keyboard shortcuts ---
      document.addEventListener('keydown', (e) => {
        // Space = pause/resume
        if (e.code === 'Space' && this.mode === 'training') {
          e.preventDefault();
          this.onPauseClick();
        }
        // Escape = stop
        if (e.code === 'Escape' && this.mode !== 'idle') {
          this.onStopClick();
        }
      });

      // --- Initial button states ---
      this.updateButtonStates();
    }

    // -----------------------------------------------------------------------
    // Button handlers
    // -----------------------------------------------------------------------

    /**
     * Start or toggle training for the selected algorithm.
     */
    onTrainClick() {
      if (this.mode === 'training') {
        this.onPauseClick();
        return;
      }

      this.mode = 'training';
      this.updateButtonStates();

      this.controller.startTraining(this.selectedAlgorithm, (update) => {
        this.onTrainingUpdate(update);
      });
    }

    /**
     * Toggle pause/resume.
     */
    onPauseClick() {
      if (this.controller.isPaused) {
        this.controller.resume();
      } else {
        this.controller.pause();
      }
      this.updateButtonStates();
    }

    /**
     * Stop all training/racing/playing.
     */
    onStopClick() {
      this.controller.stop();
      this.mode = 'idle';
      this.updateButtonStates();
    }

    /**
     * Run the test suite and display results.
     */
    onTestClick() {
      this.mode = 'testing';
      this.updateButtonStates();
      this.showTestPanel();

      if (typeof GW.runTests === 'function') {
        GW.runTests(this.onTestResult.bind(this));
      } else {
        this.onTestResult({
          name: 'Test Suite',
          passed: false,
          message: 'GW.runTests is not defined. Load the test module first.',
        });
      }
    }

    /**
     * Enter human vs AI play mode.
     */
    onPlayClick() {
      this.mode = 'playing';
      this.controller.stop();
      this.updateButtonStates();

      // Show human play panel
      const humanPanel = document.getElementById('human-panel');
      if (humanPanel) humanPanel.hidden = false;

      if (typeof GW.humanMode !== 'undefined' && GW.humanMode.start) {
        // Get trained agent if available
        let agent = null;
        if (this.controller.currentTrainer) {
          agent = this.controller.currentTrainer.agent1;
        }
        GW.humanMode.start({
          agent: agent,
          renderer: this.renderer,
          canvas: this.renderer.canvas,
          onGameEnd: (result) => {
            if (humanPanel) humanPanel.hidden = true;
            this.mode = 'idle';
            this.updateButtonStates();
          },
          onStateChange: (info) => {
            // Update game info
            const turnEl = document.getElementById('info-turn');
            if (turnEl) turnEl.textContent = info.turn;
            const statusEl = document.getElementById('info-status');
            if (statusEl) statusEl.textContent = info.isTerminal ? 'Game Over' : 'Your turn';
            if (info.territories) {
              const blueEl = document.getElementById('info-blue-territory');
              if (blueEl) blueEl.textContent = info.territories.territory1;
              const redEl = document.getElementById('info-red-territory');
              if (redEl) redEl.textContent = info.territories.territory2;
            }
          }
        });
      }
    }

    /**
     * Start an algorithm race: all algorithms compete head-to-head.
     */
    onRaceClick() {
      if (this.mode === 'race') {
        this.onPauseClick();
        return;
      }

      this.mode = 'race';
      this.updateButtonStates();

      this.controller.startRace((update) => {
        this.onRaceUpdate(update);
      });
    }

    // -----------------------------------------------------------------------
    // Update handlers (called by training callbacks)
    // -----------------------------------------------------------------------

    /**
     * Handle a training update from the controller.
     * Updates generation counter, game canvas, and metric charts.
     *
     * @param {Object} update  From TrainingController callback
     *   - generation, algorithm, metrics, lastOutcome, isRace
     */
    onTrainingUpdate(update) {
      // Generation counter
      const genEl = document.getElementById('generation');
      if (genEl) {
        genEl.textContent = update.generation.toLocaleString();
      }

      // Render latest game board
      if (update.lastOutcome && update.lastOutcome.finalState) {
        this.renderer.render(update.lastOutcome.finalState);
      }

      // Update game info panel
      if (update.lastOutcome) {
        const fs = update.lastOutcome.finalState;
        if (fs) {
          const turnEl = document.getElementById('info-turn');
          if (turnEl) turnEl.textContent = fs.turn || '—';
          const blueEl = document.getElementById('info-blue-territory');
          if (blueEl) blueEl.textContent = (fs.territories ? fs.territories.territory1 : update.lastOutcome.territory1) || 0;
          const redEl = document.getElementById('info-red-territory');
          if (redEl) redEl.textContent = (fs.territories ? fs.territories.territory2 : update.lastOutcome.territory2) || 0;
        }
      }

      // Update charts
      if (update.metrics && this.charts) {
        this.charts.updateCharts(update.metrics);
      }

      // Update stat displays
      if (update.metrics) {
        this.updateStatDisplays(update.metrics);
      }
    }

    /**
     * Handle a race update — updates both race progress bars and main charts.
     *
     * @param {Object} update  From TrainingController race callback
     *   - generation, comparative, exploitabilityChart, results, isRace
     */
    onRaceUpdate(update) {
      // Generation counter
      const genEl = document.getElementById('generation');
      if (genEl) {
        genEl.textContent = update.generation.toLocaleString();
      }

      // Race progress bars
      if (update.comparative && this.charts) {
        this.charts.updateRaceDisplay(update.comparative);
      }

      // Exploitability chart with all algorithms
      if (update.exploitabilityChart && this.charts.charts.exploitability) {
        const chart = this.charts.charts.exploitability;
        const datasets = update.exploitabilityChart.datasets || [];

        // Dynamically adjust datasets for race mode (multiple lines)
        while (chart.data.datasets.length < datasets.length) {
          chart.data.datasets.push({
            label: '',
            data: [],
            borderWidth: 2,
            tension: 0.3,
            pointRadius: 2,
            fill: false,
          });
        }

        for (let i = 0; i < datasets.length; i++) {
          chart.data.datasets[i].label = datasets[i].label;
          chart.data.datasets[i].data = datasets[i].data;
          chart.data.datasets[i].borderColor = datasets[i].borderColor;
        }

        // Remove excess datasets
        chart.data.datasets.length = datasets.length;

        chart.update('none');
      }
    }

    /**
     * Handle a test result and display it in the test panel.
     *
     * @param {Object} result  { name, passed, message }
     */
    onTestResult(result) {
      const list = document.getElementById('test-results-list');
      if (!list) return;

      // Clear placeholder on first result
      const placeholder = list.querySelector('.results-placeholder');
      if (placeholder) placeholder.remove();

      // tests.js uses result.status ('pass'|'fail'|'running')
      const passed = result.status === 'pass';
      const isRunning = result.status === 'running';

      if (isRunning) return; // skip "running" notifications

      const entry = document.createElement('div');
      entry.className = 'test-result-item ' + (passed ? 'pass' : 'fail');

      const icon = document.createElement('span');
      icon.className = 'test-result-icon';
      icon.textContent = passed ? '\u2714' : '\u2718';
      entry.appendChild(icon);

      const text = document.createElement('span');
      text.textContent = result.name + (result.message ? ' — ' + result.message : '');
      entry.appendChild(text);

      if (result.duration) {
        const dur = document.createElement('span');
        dur.style.cssText = 'margin-left:auto; color:var(--text-dim); font-size:0.75rem;';
        dur.textContent = result.duration + 'ms';
        entry.appendChild(dur);
      }

      list.appendChild(entry);
      list.scrollTop = list.scrollHeight;

      // Update summary
      const summary = document.getElementById('test-summary');
      if (summary) {
        const items = list.querySelectorAll('.test-result-item');
        const passCount = list.querySelectorAll('.pass').length;
        const failCount = list.querySelectorAll('.fail').length;
        summary.textContent = passCount + ' passed, ' + failCount + ' failed of ' + items.length + ' tests';
      }
    }

    // -----------------------------------------------------------------------
    // UI state management
    // -----------------------------------------------------------------------

    /**
     * Enable/disable buttons and update their visual states based on current mode.
     */
    updateButtonStates() {
      const isIdle = this.mode === 'idle';
      const isTraining = this.mode === 'training';
      const isRace = this.mode === 'race';
      const isPaused = this.controller.isPaused;

      this._setButtonState('btn-train', true, isTraining);
      this._setButtonState('btn-pause', isTraining || isRace, isPaused);
      this._setButtonState('btn-tests', isIdle);
      this._setButtonState('btn-play', isIdle || isTraining);
      this._setButtonState('btn-race', true, isRace);

      // Update train button
      const trainBtn = document.getElementById('btn-train');
      if (trainBtn) {
        if (isTraining && !isPaused) {
          trainBtn.innerHTML = '<span class="btn-icon">&#x23F8;</span> PAUSE';
          trainBtn.classList.add('running');
        } else {
          trainBtn.innerHTML = '<span class="btn-icon">&#x25B6;</span> TRAIN';
          trainBtn.classList.remove('running');
        }
      }

      // Update pause button text
      const pauseBtn = document.getElementById('btn-pause');
      if (pauseBtn) {
        pauseBtn.innerHTML = isPaused
          ? '<span class="btn-icon">&#x25B6;</span> RESUME'
          : '<span class="btn-icon">&#x23F8;</span> PAUSE';
      }

      // Status indicator
      const statusIndicator = document.getElementById('status-indicator');
      const statusText = document.getElementById('status-text');
      const statusInfo = document.getElementById('info-status');
      const labels = {
        idle: 'Idle',
        training: isPaused ? 'Paused' : 'Training',
        race: isPaused ? 'Paused' : 'Racing',
        playing: 'Playing vs AI',
        testing: 'Running Tests',
      };
      const label = labels[this.mode] || 'Idle';
      if (statusText) statusText.textContent = label;
      if (statusInfo) statusInfo.textContent = label;
      if (statusIndicator) {
        if (isTraining || isRace) {
          statusIndicator.classList.add('active');
        } else {
          statusIndicator.classList.remove('active');
        }
      }
    }

    /**
     * Update the numeric stat displays next to chart titles.
     * Shows current values with trend arrows.
     *
     * @param {Object} metrics  Chart data from getChartData()
     */
    updateStatDisplays(metrics) {
      if (!metrics) return;

      // --- Exploitability ---
      const expData = metrics.exploitability;
      if (expData && expData.datasets && expData.datasets[0]) {
        const vals = expData.datasets[0].data;
        if (vals.length > 0) {
          const current = vals[vals.length - 1];
          const prev = vals.length > 1 ? vals[vals.length - 2] : current;
          this._setStatValue('val-exploitability', current.toFixed(4), current, prev);
        }
      }

      // --- Entropy ---
      const entData = metrics.entropy;
      if (entData && entData.datasets && entData.datasets[0]) {
        const vals = entData.datasets[0].data;
        if (vals.length > 0) {
          const current = vals[vals.length - 1];
          const prev = vals.length > 1 ? vals[vals.length - 2] : current;
          this._setStatValue('val-entropy', current.toFixed(3), current, prev);
        }
      }

      // --- Win rate (average iterate) ---
      const wrData = metrics.winRates;
      if (wrData && wrData.datasets && wrData.datasets[2]) {
        const vals = wrData.datasets[2].data; // Avg-iterate is dataset index 2
        if (vals.length > 0) {
          const current = vals[vals.length - 1];
          const prev = vals.length > 1 ? vals[vals.length - 2] : current;
          this._setStatValue('val-winrate', (current * 100).toFixed(1) + '%', current, prev);
        }
      }
    }

    /**
     * Select a new algorithm.
     * If training is active, stops and restarts with the new algorithm.
     *
     * @param {string} algo  Algorithm identifier
     */
    selectAlgorithm(algo) {
      this.selectedAlgorithm = algo;

      // Update dropdown if present
      const algoSelect = document.getElementById('algo-select');
      if (algoSelect) algoSelect.value = algo;

      // If actively training, restart with new algorithm
      if (this.mode === 'training') {
        this.controller.stop();
        // Brief delay to let stop propagate, then restart
        setTimeout(() => {
          this.controller.startTraining(algo, (update) => {
            this.onTrainingUpdate(update);
          });
        }, 50);
      }
    }

    /**
     * Show the test results panel.
     */
    showTestPanel() {
      const panel = document.getElementById('test-panel');
      if (panel) {
        panel.hidden = false;
        // Clear previous results
        const list = document.getElementById('test-results-list');
        if (list) list.innerHTML = '<p class="results-placeholder">Running tests...</p>';
        const summary = document.getElementById('test-summary');
        if (summary) summary.textContent = '';
      }
    }

    hideTestPanel() {
      const panel = document.getElementById('test-panel');
      if (panel) panel.hidden = true;
      this.mode = 'idle';
      this.updateButtonStates();
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    /**
     * Bind a click handler to a button by DOM id, with null safety.
     */
    _bindButton(id, handler) {
      const el = document.getElementById(id);
      if (el) {
        el.addEventListener('click', handler);
      }
    }

    /**
     * Set a button's enabled/disabled and active/inactive state.
     */
    _setButtonState(id, enabled, active) {
      const el = document.getElementById(id);
      if (!el) return;

      el.disabled = !enabled;

      if (active) {
        el.classList.add('active');
      } else {
        el.classList.remove('active');
      }
    }

    /**
     * Update a stat value element with trend arrow.
     *
     * @param {string} id       DOM id of the stat element
     * @param {string} display  Formatted display string
     * @param {number} current  Current numeric value
     * @param {number} prev     Previous numeric value (for trend)
     */
    _setStatValue(id, display, current, prev) {
      const el = document.getElementById(id);
      if (!el) return;

      const diff = current - prev;
      let arrow = '\u2192'; // right arrow (stable)
      let arrowColor = COLORS.textMuted;

      if (Math.abs(diff) > 0.001) {
        if (diff > 0) {
          arrow = '\u2197'; // up-right
          arrowColor = COLORS.agent2; // red for increasing (often bad for exploitability)
        } else {
          arrow = '\u2198'; // down-right
          arrowColor = COLORS.green;  // green for decreasing (good for exploitability)
        }
      }

      el.innerHTML =
        '<span style="color:' + COLORS.textBright + '">' + display + '</span>' +
        ' <span style="color:' + arrowColor + '; font-size: 0.85em">' + arrow + '</span>';
    }
  }

  // ---------------------------------------------------------------------------
  // Attach to window.GridWar
  // ---------------------------------------------------------------------------

  GW.GameRenderer = GameRenderer;
  GW.ChartManager = ChartManager;
  GW.UIController = UIController;

  // ---------------------------------------------------------------------------
  // Initialize on DOM ready
  // ---------------------------------------------------------------------------

  document.addEventListener('DOMContentLoaded', function () {
    const ui = new UIController();
    ui.init();
    GW.ui = ui;
  });

})();
