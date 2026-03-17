// =============================================================================
// human-vs-ai.js — Human vs AI Play Mode for Grid War
// =============================================================================
// Provides an interactive play mode where a human player competes against a
// trained AI agent, with full transparency into the AI's decision-making
// process including policy heatmaps and post-game move analysis.
//
// Depends on: game-engine.js (GridWarGame), algorithms.js (agent classes)
// Attaches to: window.GridWar
// =============================================================================

(function () {
  'use strict';

  const GW = window.GridWar || (window.GridWar = {});

  // Action names for display
  const ACTION_NAMES = [
    'UP', 'DOWN', 'LEFT', 'RIGHT',
    'WALL_UP', 'WALL_DOWN', 'WALL_LEFT', 'WALL_RIGHT',
    'CLAIM'
  ];

  // Direction vectors matching game-engine.js: [dy, dx]
  const DIRECTIONS = [
    [-1, 0],  // UP
    [1, 0],   // DOWN
    [0, -1],  // LEFT
    [0, 1]    // RIGHT
  ];

  /** Promise-based delay for showing AI thinking animation. */
  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  // ---------------------------------------------------------------------------
  // HumanVsAIMode — interactive play against a trained agent
  // ---------------------------------------------------------------------------

  class HumanVsAIMode {
    constructor() {
      // Game state
      this.game = null;
      this.isHumanTurn = true;  // human is always player 1

      // AI configuration
      this.aiAgent = null;
      this.difficulty = 'current'; // 'easy' (gen 50), 'medium' (gen 500), 'hard' (current best)

      // Rendering and interaction
      this.renderer = null;       // must be set externally before start()
      this.canvas = null;         // canvas element for click handling

      // Trajectory recording for post-game analysis
      this.trajectory = [];

      // Callbacks
      this.onGameEnd = null;      // called with outcome when game ends
      this.onStateChange = null;  // called after each move pair for UI updates

      // Interaction state
      this.selectedAction = null;
      this.wallPlacementMode = false; // shift+click or toggle for wall actions
      this._clickHandler = null;      // bound click handler for cleanup
    }

    /**
     * Start a new human vs AI game.
     *
     * @param {Object} options
     * @param {Object} options.agent      - Trained agent to play against (must have selectAction or selectActionFromAverage)
     * @param {Object} options.renderer   - Renderer with render(), highlightValidMoves(), renderHeatmap() methods
     * @param {HTMLCanvasElement} options.canvas - Canvas element for mouse interaction
     * @param {string} options.difficulty - 'easy', 'medium', or 'hard'
     * @param {Function} options.onGameEnd - Callback when game ends
     * @param {Function} options.onStateChange - Callback after each move
     */
    start(options = {}) {
      // Configure from options
      if (options.agent) this.aiAgent = options.agent;
      if (options.renderer) this.renderer = options.renderer;
      if (options.canvas) this.canvas = options.canvas;
      if (options.difficulty) this.difficulty = options.difficulty;
      if (options.onGameEnd) this.onGameEnd = options.onGameEnd;
      if (options.onStateChange) this.onStateChange = options.onStateChange;

      // Fall back to a fresh LinearCFR agent if none provided
      if (!this.aiAgent) {
        this.aiAgent = new GW.LinearCFRAgent();
      }

      // Initialize game state
      this.game = new GW.GridWarGame();
      this.trajectory = [];
      this.isHumanTurn = true;
      this.selectedAction = null;
      this.wallPlacementMode = false;

      // Attach canvas click handler
      this._attachClickHandler();

      // Render initial board and show valid moves
      this.render();
      this.showValidMoves();
    }

    /**
     * Stop the current game and clean up event listeners.
     */
    stop() {
      this._detachClickHandler();
      this.game = null;
      this.isHumanTurn = false;
    }

    // -------------------------------------------------------------------------
    // Input handling
    // -------------------------------------------------------------------------

    /**
     * Attach click handler to the canvas element.
     * Listens for clicks and converts pixel coordinates to game actions.
     */
    _attachClickHandler() {
      if (!this.canvas) return;

      // Remove any existing handler first
      this._detachClickHandler();

      this._clickHandler = (event) => {
        const rect = this.canvas.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;

        // Check for shift key (wall placement mode)
        this.wallPlacementMode = event.shiftKey;

        this.handleCanvasClick(x, y);
      };

      this.canvas.addEventListener('click', this._clickHandler);
    }

    /**
     * Remove the click handler from the canvas.
     */
    _detachClickHandler() {
      if (this.canvas && this._clickHandler) {
        this.canvas.removeEventListener('click', this._clickHandler);
        this._clickHandler = null;
      }
    }

    /**
     * Process a canvas click at pixel coordinates (x, y).
     * Converts to grid cell, determines action, validates, and executes.
     *
     * @param {number} x - pixel x
     * @param {number} y - pixel y
     */
    handleCanvasClick(x, y) {
      if (!this.isHumanTurn || !this.game || this.game.isTerminal()) return;

      // Convert pixel coordinates to grid cell
      const cell = this._cellFromPixel(x, y);
      if (!cell) return;

      // Determine which action this click represents
      const action = this.cellToAction(cell);
      if (action === null || action === undefined) return;

      // Validate action is legal
      const validMask = this.game.getValidActions(1); // human is player 1
      if (!validMask[action]) return;

      // Execute the human's move (triggers AI response)
      this.executeHumanMove(action);
    }

    /**
     * Convert pixel coordinates to grid cell {x, y}.
     * If a renderer with cellFromPixel is available, delegates to it.
     * Otherwise computes from canvas dimensions and grid size.
     *
     * @param {number} px - pixel x
     * @param {number} py - pixel y
     * @returns {{x: number, y: number}|null}
     */
    _cellFromPixel(px, py) {
      // Delegate to renderer if it has this capability
      if (this.renderer && typeof this.renderer.cellFromPixel === 'function') {
        return this.renderer.cellFromPixel(px, py);
      }

      // Fallback: compute from canvas size
      if (!this.canvas || !this.game) return null;

      const gridSize = this.game.gridSize;
      const cellW = this.canvas.width / gridSize;
      const cellH = this.canvas.height / gridSize;

      const gridX = Math.floor(px / cellW);
      const gridY = Math.floor(py / cellH);

      if (gridX < 0 || gridX >= gridSize || gridY < 0 || gridY >= gridSize) {
        return null;
      }

      return { x: gridX, y: gridY };
    }

    /**
     * Given a clicked grid cell, determine the action relative to player 1's
     * current position.
     *
     * Click semantics:
     *   - Click on own position: CLAIM (action 8)
     *   - Click on adjacent cell (no shift): MOVE in that direction (actions 0-3)
     *   - Click on adjacent cell (shift held): WALL in that direction (actions 4-7)
     *   - Click on non-adjacent cell: null (invalid)
     *
     * @param {{x: number, y: number}} cell
     * @returns {number|null} action index or null
     */
    cellToAction(cell) {
      const pos = this.game.player1Pos;

      // Click on own position -> CLAIM
      if (cell.x === pos.x && cell.y === pos.y) {
        return GW.ACTION_CLAIM; // 8
      }

      // Compute delta from player position to clicked cell
      const dx = cell.x - pos.x;
      const dy = cell.y - pos.y;

      // Must be exactly one step in a cardinal direction
      if (Math.abs(dx) + Math.abs(dy) !== 1) {
        return null; // not adjacent
      }

      // Map (dy, dx) to direction index
      // DIRECTIONS: [[-1,0], [1,0], [0,-1], [0,1]] = UP, DOWN, LEFT, RIGHT
      let dirIndex = -1;
      for (let d = 0; d < 4; d++) {
        if (DIRECTIONS[d][0] === dy && DIRECTIONS[d][1] === dx) {
          dirIndex = d;
          break;
        }
      }

      if (dirIndex === -1) return null;

      // Shift key: wall placement (actions 4-7), otherwise movement (actions 0-3)
      if (this.wallPlacementMode) {
        return 4 + dirIndex; // WALL_UP, WALL_DOWN, WALL_LEFT, WALL_RIGHT
      } else {
        return dirIndex; // UP, DOWN, LEFT, RIGHT
      }
    }

    /**
     * Allow direct action selection via API (for keyboard input or UI buttons).
     *
     * @param {number} action - action index (0-8)
     */
    submitAction(action) {
      if (!this.isHumanTurn || !this.game || this.game.isTerminal()) return;
      if (action < 0 || action >= GW.NUM_ACTIONS) return;

      const validMask = this.game.getValidActions(1);
      if (!validMask[action]) return;

      this.executeHumanMove(action);
    }

    // -------------------------------------------------------------------------
    // Move execution
    // -------------------------------------------------------------------------

    /**
     * Execute a human move and trigger the AI's response.
     *
     * Flow:
     *   1. Lock human input
     *   2. Get AI's action from its strategy
     *   3. Compute and display AI policy heatmap (transparency)
     *   4. Brief pause to show AI "thinking"
     *   5. Execute simultaneous move
     *   6. Check for game end
     *   7. Unlock human input and show valid moves
     *
     * @param {number} humanAction - validated action index
     */
    async executeHumanMove(humanAction) {
      this.isHumanTurn = false;

      // --- AI decision making ---
      const stateKey = this.game.stateToKey();
      const validMask2 = this.game.getValidActions(2); // AI is player 2

      // Get AI's action — prefer average strategy (Nash-converging) for deployment
      const aiAction = this._getAIAction(stateKey, validMask2);

      // Get full AI policy distribution for transparency display
      const aiPolicy = this.getAIPolicy(stateKey, validMask2);

      // Get AI's "opinion" of the current state
      const aiValueEstimate = this.getAIValue();

      // --- Record trajectory for post-game analysis ---
      this.trajectory.push({
        turn: this.game.turn,
        state: stateKey,
        humanAction: humanAction,
        aiAction: aiAction,
        aiPolicy: aiPolicy,
        validMask1: Array.from(this.game.getValidActions(1)),
        validMask2: Array.from(validMask2),
        aiValueEstimate: aiValueEstimate,
        territories: this.game.computeTerritory()
      });

      // --- Show AI thinking (policy heatmap on the grid) ---
      if (this.renderer && typeof this.renderer.renderHeatmap === 'function') {
        this.renderer.renderHeatmap(aiPolicy, 2, this.game);
        await delay(500); // pause so user can see the AI's probability distribution
      }

      // --- Execute simultaneous moves ---
      this.game.step(humanAction, aiAction);

      // --- Render updated board ---
      this.render();

      // --- Notify state change listeners ---
      if (this.onStateChange) {
        this.onStateChange({
          turn: this.game.turn,
          humanAction: humanAction,
          aiAction: aiAction,
          aiPolicy: aiPolicy,
          territories: this.game.computeTerritory(),
          isTerminal: this.game.isTerminal()
        });
      }

      // --- Check for game end ---
      if (this.game.isTerminal()) {
        this._handleGameOver();
        return;
      }

      // --- Next human turn ---
      this.isHumanTurn = true;
      this.showValidMoves();
    }

    /**
     * Get AI's chosen action, preferring the average strategy (which converges
     * to Nash equilibrium) over the last-iterate strategy (which oscillates).
     *
     * @param {string} stateKey
     * @param {Array} validMask
     * @returns {number} action index
     */
    _getAIAction(stateKey, validMask) {
      // Prefer average strategy for deployment (Nash-converging)
      if (typeof this.aiAgent.selectActionFromAverage === 'function') {
        return this.aiAgent.selectActionFromAverage(stateKey, validMask);
      }

      // Fall back to current policy
      if (typeof this.aiAgent.selectAction === 'function') {
        return this.aiAgent.selectAction(stateKey, validMask);
      }

      // Last resort: random
      return GW.sampleFromDistribution(GW.uniformDist(validMask));
    }

    // -------------------------------------------------------------------------
    // AI transparency — policy and value inspection
    // -------------------------------------------------------------------------

    /**
     * Get the AI's full probability distribution over actions at this state.
     * This is what gets displayed as a heatmap for transparency.
     *
     * @param {string} stateKey
     * @param {Array} validMask
     * @returns {Float64Array} probability distribution over 9 actions
     */
    getAIPolicy(stateKey, validMask) {
      // For RM/CFR agents: use the Nash-converging average strategy
      if (typeof this.aiAgent.getAverageStrategy === 'function') {
        const avg = this.aiAgent.getAverageStrategy(stateKey);
        if (avg) return avg;
      }

      // For RM/CFR agents: use current regret-matched strategy
      if (typeof this.aiAgent.getStrategy === 'function') {
        return this.aiAgent.getStrategy(stateKey, validMask);
      }

      // For PPO agents: use the last-iterate policy
      if (typeof this.aiAgent.getLastIterateStrategy === 'function') {
        return this.aiAgent.getLastIterateStrategy(stateKey, validMask);
      }

      // Fallback: uniform over valid actions
      return GW.uniformDist(validMask);
    }

    /**
     * Get a rough value estimate for the current game state from the AI's
     * perspective. Based on territory differential normalized to [-1, 1].
     *
     * Positive = AI is winning, negative = human is winning.
     *
     * @returns {number} value estimate in [-1, 1]
     */
    getAIValue() {
      if (!this.game) return 0;
      const terr = this.game.computeTerritory();
      const total = this.game.gridSize * this.game.gridSize;
      // AI is player 2, so positive = good for AI
      return (terr.territory2 - terr.territory1) / total;
    }

    // -------------------------------------------------------------------------
    // Rendering helpers
    // -------------------------------------------------------------------------

    /**
     * Render the current game state.
     */
    render() {
      if (!this.renderer || !this.game) return;

      if (typeof this.renderer.render === 'function') {
        this.renderer.render(this.game);
      }
    }

    /**
     * Highlight valid moves for the human player on the grid.
     * Shows which cells the human can click on.
     */
    showValidMoves() {
      if (!this.renderer || !this.game) return;

      const validMask = this.game.getValidActions(1); // human is player 1

      if (typeof this.renderer.highlightValidMoves === 'function') {
        this.renderer.highlightValidMoves(validMask, this.game.player1Pos);
      }
    }

    // -------------------------------------------------------------------------
    // Game over and analysis
    // -------------------------------------------------------------------------

    /**
     * Handle game over: compute outcome, run analysis, notify callback.
     */
    _handleGameOver() {
      this.isHumanTurn = false;
      this._detachClickHandler();

      const outcome = this.game.getOutcome();

      // Run post-game analysis
      const analysis = this.analyzeGame();

      // Show analysis in DOM if an analysis panel exists
      this.showPostGameAnalysis(outcome, analysis);

      // Notify callback
      if (this.onGameEnd) {
        this.onGameEnd({
          outcome: outcome,
          analysis: analysis,
          trajectory: this.trajectory
        });
      }
    }

    /**
     * Analyze the game trajectory, comparing human moves to what the AI's
     * policy suggests. Each move is classified as optimal or suboptimal
     * based on the AI's strategy distribution.
     *
     * @returns {Array<Object>} per-move analysis
     */
    analyzeGame() {
      const moves = [];

      for (const entry of this.trajectory) {
        // What probability did the AI's policy assign to the human's move?
        // Higher = more aligned with equilibrium play.
        const humanActionProb = entry.aiPolicy
          ? (entry.aiPolicy[entry.humanAction] || 0)
          : 0.5;

        // What action would the AI have played in the human's position?
        // (Using the AI's own average strategy as a proxy for optimal play.)
        const optimalAction = this._findOptimalAction(entry.aiPolicy, entry.validMask1);

        moves.push({
          turn: entry.turn,
          humanAction: entry.humanAction,
          aiAction: entry.aiAction,
          humanActionProb: humanActionProb,
          optimalAction: optimalAction,
          wasOptimal: entry.humanAction === optimalAction,
          aiValueEstimate: entry.aiValueEstimate,
          territories: entry.territories
        });
      }

      return moves;
    }

    /**
     * Find the action with highest probability in the policy, restricted to
     * valid actions.
     *
     * @param {Float64Array|null} policy
     * @param {Array} validMask
     * @returns {number} action index
     */
    _findOptimalAction(policy, validMask) {
      if (!policy) return 0;

      let bestAction = -1;
      let bestProb = -1;

      for (let a = 0; a < policy.length; a++) {
        if (validMask && !validMask[a]) continue;
        if (policy[a] > bestProb) {
          bestProb = policy[a];
          bestAction = a;
        }
      }

      return bestAction >= 0 ? bestAction : 0;
    }

    /**
     * Render post-game analysis into the DOM.
     * Looks for an element with id 'analysis-panel' and populates it with:
     *   1. Final result (win/loss/draw, territory counts)
     *   2. Move-by-move analysis with optimal/suboptimal classification
     *   3. Summary statistics
     *
     * @param {Object} outcome - from game.getOutcome()
     * @param {Array} analysis - from analyzeGame()
     */
    showPostGameAnalysis(outcome, analysis) {
      const panel = document.getElementById('analysis-panel');
      if (!panel) return;

      panel.innerHTML = this._buildAnalysisHTML(outcome, analysis);
      panel.classList.add('visible');
    }

    /**
     * Build the HTML for the post-game analysis panel.
     *
     * @param {Object} outcome
     * @param {Array} analysis
     * @returns {string} HTML string
     */
    _buildAnalysisHTML(outcome, analysis) {
      // --- Header: result and score ---
      let html = '<div class="analysis-header">';

      if (outcome.winner === 1) {
        html += '<h3 class="result-win">YOU WIN!</h3>';
      } else if (outcome.winner === 2) {
        html += '<h3 class="result-loss">AI WINS</h3>';
      } else {
        html += '<h3 class="result-draw">DRAW</h3>';
      }

      html += '<p class="territory-score">';
      html += 'Territory: You <strong>' + outcome.territory1 + '</strong>';
      html += ' &mdash; AI <strong>' + outcome.territory2 + '</strong>';
      html += '</p>';
      html += '</div>';

      // --- Summary statistics ---
      const suboptimalMoves = analysis.filter(m => !m.wasOptimal);
      const totalMoves = analysis.length;
      const optimalRate = totalMoves > 0
        ? ((totalMoves - suboptimalMoves.length) / totalMoves * 100).toFixed(0)
        : 0;

      html += '<div class="analysis-summary">';
      html += '<p><strong>' + optimalRate + '%</strong> of your moves matched AI-optimal play</p>';
      html += '<p>' + suboptimalMoves.length + ' of ' + totalMoves + ' moves were suboptimal</p>';
      html += '</div>';

      // --- Move-by-move breakdown ---
      html += '<div class="analysis-moves">';
      html += '<h4>Move-by-Move Analysis</h4>';

      for (const move of analysis) {
        const cls = move.wasOptimal ? 'move-optimal' : 'move-suboptimal';
        const icon = move.wasOptimal ? '&#10003;' : '&#10007;';

        html += '<div class="move-analysis ' + cls + '">';
        html += '<span class="move-icon">' + icon + '</span>';
        html += '<span class="move-turn">Turn ' + move.turn + '</span>';
        html += '<span class="move-action">You: ' + ACTION_NAMES[move.humanAction] + '</span>';

        if (!move.wasOptimal && move.optimalAction >= 0) {
          html += '<span class="move-suggestion">';
          html += 'Optimal: ' + ACTION_NAMES[move.optimalAction];
          html += ' (' + (move.humanActionProb * 100).toFixed(0) + '% match)';
          html += '</span>';
        }

        // Territory snapshot
        if (move.territories) {
          html += '<span class="move-territory">';
          html += move.territories.territory1 + '-' + move.territories.territory2;
          html += '</span>';
        }

        html += '</div>';
      }

      html += '</div>';

      // --- AI value graph (text-based sparkline) ---
      if (analysis.length > 0) {
        html += '<div class="analysis-value-trend">';
        html += '<h4>AI Confidence Over Time</h4>';
        html += '<p class="value-description">';
        html += 'Positive = AI confident, Negative = Human advantage';
        html += '</p>';
        html += '<div class="value-bars">';

        for (const move of analysis) {
          const val = move.aiValueEstimate;
          const width = Math.abs(val) * 100;
          const side = val >= 0 ? 'ai-ahead' : 'human-ahead';
          html += '<div class="value-bar ' + side + '" ';
          html += 'style="width:' + Math.min(width, 100) + '%">';
          html += 'T' + move.turn;
          html += '</div>';
        }

        html += '</div>';
        html += '</div>';
      }

      return html;
    }

    // -------------------------------------------------------------------------
    // State access for external UI
    // -------------------------------------------------------------------------

    /**
     * Get current game info for external UI rendering.
     *
     * @returns {Object|null}
     */
    getGameInfo() {
      if (!this.game) return null;

      const terr = this.game.computeTerritory();

      return {
        turn: this.game.turn,
        maxTurns: this.game.maxTurns,
        isHumanTurn: this.isHumanTurn,
        isTerminal: this.game.isTerminal(),
        territory1: terr.territory1,
        territory2: terr.territory2,
        player1Pos: { x: this.game.player1Pos.x, y: this.game.player1Pos.y },
        player2Pos: { x: this.game.player2Pos.x, y: this.game.player2Pos.y },
        difficulty: this.difficulty,
        movesPlayed: this.trajectory.length
      };
    }

    /**
     * Get the trajectory for external analysis or replay.
     *
     * @returns {Array}
     */
    getTrajectory() {
      return this.trajectory.slice(); // defensive copy
    }
  }

  // ---------------------------------------------------------------------------
  // Export to window.GridWar
  // ---------------------------------------------------------------------------

  GW.HumanVsAIMode = HumanVsAIMode;

  // Convenience: single global instance for quick usage
  GW.humanMode = new HumanVsAIMode();

})();
