/**
 * Grid War - Game Engine
 * =====================
 * A 10x10 territory control game designed for multi-agent reinforcement learning research.
 *
 * State space: 10x10 grid with 5-channel per-cell encoding
 *   ch0: empty, ch1: agent1, ch2: agent2, ch3: wall1, ch4: wall2
 *
 * Action space: 9 discrete actions (4 move, 4 wall, 1 claim)
 *
 * Key game-theoretic properties:
 *   - Zero-sum: r1 = -r2
 *   - Symmetric: identical action/observation spaces via perspective flipping
 *   - Simultaneous moves: both agents act without seeing the other's choice (normal-form per turn)
 *   - Territorial: incentivizes long-horizon spatial reasoning and enclosure strategies
 *
 * Research notes:
 *   The perspective-flipped state tensor (getStateTensor) ensures a single neural network
 *   can play both sides. "Self" is always in channels 1,3 and "opponent" in channels 2,4.
 *   This is critical for self-play training where one network parameterizes both players.
 */

window.GridWar = window.GridWar || {};

(function (exports) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Constants
  // ---------------------------------------------------------------------------

  /** Cell channel indices */
  var CH_EMPTY  = 0;
  var CH_AGENT1 = 1;
  var CH_AGENT2 = 2;
  var CH_WALL1  = 3;
  var CH_WALL2  = 4;
  var NUM_CHANNELS = 5;

  /** Action indices */
  var ACTION_UP         = 0;
  var ACTION_DOWN       = 1;
  var ACTION_LEFT       = 2;
  var ACTION_RIGHT      = 3;
  var ACTION_WALL_UP    = 4;
  var ACTION_WALL_DOWN  = 5;
  var ACTION_WALL_LEFT  = 6;
  var ACTION_WALL_RIGHT = 7;
  var ACTION_CLAIM      = 8;
  var NUM_ACTIONS = 9;

  /** Direction vectors: [dy, dx] for UP, DOWN, LEFT, RIGHT */
  var DIRECTIONS = [
    [-1, 0],  // UP
    [1, 0],   // DOWN
    [0, -1],  // LEFT
    [0, 1]    // RIGHT
  ];

  // Export constants for external use (e.g., agents, UI)
  exports.CH_EMPTY  = CH_EMPTY;
  exports.CH_AGENT1 = CH_AGENT1;
  exports.CH_AGENT2 = CH_AGENT2;
  exports.CH_WALL1  = CH_WALL1;
  exports.CH_WALL2  = CH_WALL2;
  exports.NUM_CHANNELS = NUM_CHANNELS;
  exports.NUM_ACTIONS  = NUM_ACTIONS;

  exports.ACTION_UP         = ACTION_UP;
  exports.ACTION_DOWN       = ACTION_DOWN;
  exports.ACTION_LEFT       = ACTION_LEFT;
  exports.ACTION_RIGHT      = ACTION_RIGHT;
  exports.ACTION_WALL_UP    = ACTION_WALL_UP;
  exports.ACTION_WALL_DOWN  = ACTION_WALL_DOWN;
  exports.ACTION_WALL_LEFT  = ACTION_WALL_LEFT;
  exports.ACTION_WALL_RIGHT = ACTION_WALL_RIGHT;
  exports.ACTION_CLAIM      = ACTION_CLAIM;

  exports.ACTION_NAMES = [
    'UP', 'DOWN', 'LEFT', 'RIGHT',
    'WALL_UP', 'WALL_DOWN', 'WALL_LEFT', 'WALL_RIGHT',
    'CLAIM'
  ];

  // ---------------------------------------------------------------------------
  // GridWarGame
  // ---------------------------------------------------------------------------

  /**
   * Core game class. Maintains the full game state and enforces rules.
   *
   * @param {number} gridSize  Board dimension (default 10)
   * @param {number} maxTurns  Turn limit (default 100)
   */
  function GridWarGame(gridSize, maxTurns) {
    this.gridSize = gridSize || 10;
    this.maxTurns = maxTurns || 100;
    this.turn = 0;

    // Grid is stored as a flat Uint8Array: grid[y * gridSize + x] holds the cell type.
    // We use a single value per cell (not one-hot) for compact storage. The 5-channel
    // tensor representation is built on demand by getStateTensor().
    this.grid = new Uint8Array(this.gridSize * this.gridSize);

    // Agent positions: {x, y}
    this.player1Pos = { x: 0, y: 0 };
    this.player2Pos = { x: this.gridSize - 1, y: this.gridSize - 1 };

    // Place agents on the grid
    this._setCell(0, 0, CH_AGENT1);
    this._setCell(this.gridSize - 1, this.gridSize - 1, CH_AGENT2);

    // Cached territory counts, invalidated on every step
    this._territoryCache = null;
  }

  // -- Internal helpers -------------------------------------------------------

  /**
   * Flat index into the grid array.
   */
  GridWarGame.prototype._idx = function (x, y) {
    return y * this.gridSize + x;
  };

  /**
   * Read cell value at (x, y).
   */
  GridWarGame.prototype._getCell = function (x, y) {
    return this.grid[this._idx(x, y)];
  };

  /**
   * Write cell value at (x, y).
   */
  GridWarGame.prototype._setCell = function (x, y, value) {
    this.grid[this._idx(x, y)] = value;
    this._territoryCache = null; // invalidate cache
  };

  /**
   * Bounds check.
   */
  GridWarGame.prototype._inBounds = function (x, y) {
    return x >= 0 && x < this.gridSize && y >= 0 && y < this.gridSize;
  };

  // -- Public API: State observation ------------------------------------------

  /**
   * Returns a plain-object snapshot of the current game state.
   * Useful for serialization, debugging, and UI rendering.
   */
  GridWarGame.prototype.getState = function () {
    var territories = this.computeTerritory();
    return {
      grid: Array.from(this.grid),               // flat array, row-major
      gridSize: this.gridSize,
      player1Pos: { x: this.player1Pos.x, y: this.player1Pos.y },
      player2Pos: { x: this.player2Pos.x, y: this.player2Pos.y },
      turn: this.turn,
      maxTurns: this.maxTurns,
      territories: territories
    };
  };

  /**
   * Returns a Float32Array of length gridSize*gridSize*5 encoding the board
   * from the perspective of the given player.
   *
   * Layout: for each cell (row-major), 5 channels in order:
   *   [empty, self_agent, opponent_agent, self_wall, opponent_wall]
   *
   * For player 1 this is the raw encoding. For player 2 we swap channels
   * 1<->2 and 3<->4 so the network always sees itself in channels 1,3.
   * This symmetry is essential for self-play: one network can play both sides.
   *
   * @param {number} playerId  1 or 2
   * @returns {Float32Array}
   */
  GridWarGame.prototype.getStateTensor = function (playerId) {
    var size = this.gridSize * this.gridSize * NUM_CHANNELS;
    var tensor = new Float32Array(size);

    // Channel mapping based on perspective
    var chSelfAgent, chOppAgent, chSelfWall, chOppWall;
    if (playerId === 1) {
      chSelfAgent = CH_AGENT1; chOppAgent = CH_AGENT2;
      chSelfWall  = CH_WALL1;  chOppWall  = CH_WALL2;
    } else {
      chSelfAgent = CH_AGENT2; chOppAgent = CH_AGENT1;
      chSelfWall  = CH_WALL2;  chOppWall  = CH_WALL1;
    }

    for (var i = 0; i < this.gridSize * this.gridSize; i++) {
      var base = i * NUM_CHANNELS;
      var cell = this.grid[i];

      // One-hot encode the cell into the 5 channels
      if (cell === CH_EMPTY) {
        tensor[base + 0] = 1.0;
      } else if (cell === chSelfAgent) {
        tensor[base + 1] = 1.0;
      } else if (cell === chOppAgent) {
        tensor[base + 2] = 1.0;
      } else if (cell === chSelfWall) {
        tensor[base + 3] = 1.0;
      } else if (cell === chOppWall) {
        tensor[base + 4] = 1.0;
      }
    }

    return tensor;
  };

  /**
   * Returns a boolean array of length 9 indicating which actions are legal
   * for the given player.
   *
   * Movement is legal if the target cell is empty or the player's own wall.
   * Wall placement is legal if the target cell is empty.
   * CLAIM is always legal (it may be a no-op if no territory can be claimed).
   *
   * @param {number} playerId  1 or 2
   * @returns {boolean[]}
   */
  GridWarGame.prototype.getValidActions = function (playerId) {
    var pos = (playerId === 1) ? this.player1Pos : this.player2Pos;
    var selfWall = (playerId === 1) ? CH_WALL1 : CH_WALL2;
    var valid = new Array(NUM_ACTIONS);

    // Movement actions (0-3)
    for (var d = 0; d < 4; d++) {
      var ny = pos.y + DIRECTIONS[d][0];
      var nx = pos.x + DIRECTIONS[d][1];
      if (this._inBounds(nx, ny)) {
        var cell = this._getCell(nx, ny);
        // Can move into empty cell or own wall (reclaiming wall position)
        valid[d] = (cell === CH_EMPTY || cell === selfWall);
      } else {
        valid[d] = false;
      }
    }

    // Wall placement actions (4-7): place wall in adjacent cell if empty
    for (var d = 0; d < 4; d++) {
      var ny = pos.y + DIRECTIONS[d][0];
      var nx = pos.x + DIRECTIONS[d][1];
      if (this._inBounds(nx, ny)) {
        valid[4 + d] = (this._getCell(nx, ny) === CH_EMPTY);
      } else {
        valid[4 + d] = false;
      }
    }

    // CLAIM is always available as an action (may be a no-op)
    valid[ACTION_CLAIM] = true;

    return valid;
  };

  /**
   * Whether the game has ended.
   */
  GridWarGame.prototype.isTerminal = function () {
    return this.turn >= this.maxTurns;
  };

  /**
   * Computes the final outcome. Should be called after isTerminal() returns true.
   *
   * Reward is zero-sum and normalized to [-1, 1]:
   *   r1 = (territory1 - territory2) / totalCells
   *   r2 = -r1
   *
   * @returns {{reward1: number, reward2: number, territory1: number, territory2: number, winner: number}}
   *   winner: 1, 2, or 0 (draw)
   */
  GridWarGame.prototype.getOutcome = function () {
    var terr = this.computeTerritory();
    var total = this.gridSize * this.gridSize;
    var r1 = (terr.territory1 - terr.territory2) / total;

    return {
      reward1: r1,
      reward2: -r1,
      territory1: terr.territory1,
      territory2: terr.territory2,
      winner: r1 > 0 ? 1 : (r1 < 0 ? 2 : 0)
    };
  };

  /**
   * Deep-copies the game state for tree search or rollout purposes.
   * @returns {GridWarGame}
   */
  GridWarGame.prototype.clone = function () {
    var copy = new GridWarGame(this.gridSize, this.maxTurns);
    copy.turn = this.turn;
    copy.grid = new Uint8Array(this.grid);
    copy.player1Pos = { x: this.player1Pos.x, y: this.player1Pos.y };
    copy.player2Pos = { x: this.player2Pos.x, y: this.player2Pos.y };
    copy._territoryCache = null;
    return copy;
  };

  // -- Public API: Actions ----------------------------------------------------

  /**
   * Advances the game by one turn with simultaneous actions from both players.
   *
   * Simultaneous move resolution (normal-form game per turn):
   *   1. Compute intended effects of both actions independently.
   *   2. Detect conflicts (both target same cell).
   *   3. Apply non-conflicting effects; discard conflicting ones.
   *   4. Process CLAIM actions via flood-fill.
   *   5. Increment turn counter.
   *
   * @param {number} action1  Action index for player 1 (0-8)
   * @param {number} action2  Action index for player 2 (0-8)
   * @returns {{reward1: number, reward2: number}}  Intermediate step reward (zero-sum territory delta)
   */
  GridWarGame.prototype.step = function (action1, action2) {
    if (this.isTerminal()) {
      throw new Error('Game is already terminal at turn ' + this.turn);
    }

    // Resolve the intentions of each player
    var intent1 = this._resolveIntent(1, action1);
    var intent2 = this._resolveIntent(2, action2);

    // Detect and resolve conflicts for simultaneous moves
    this._applySimultaneous(intent1, intent2);

    // Process CLAIM actions after movement/walls are resolved
    if (action1 === ACTION_CLAIM || action2 === ACTION_CLAIM) {
      this._processClaims();
    }

    this.turn++;
    this._territoryCache = null;

    // Return intermediate reward (useful for shaped reward experiments)
    var terr = this.computeTerritory();
    var total = this.gridSize * this.gridSize;
    var r1 = (terr.territory1 - terr.territory2) / total;
    return { reward1: r1, reward2: -r1 };
  };

  /**
   * Determines the intended effect of an action for a player, without
   * applying it to the board. Returns an intent object describing what
   * the player wants to do.
   *
   * @param {number} playerId
   * @param {number} action
   * @returns {Object} intent
   */
  GridWarGame.prototype._resolveIntent = function (playerId, action) {
    var pos = (playerId === 1) ? this.player1Pos : this.player2Pos;
    var selfAgent = (playerId === 1) ? CH_AGENT1 : CH_AGENT2;
    var selfWall  = (playerId === 1) ? CH_WALL1  : CH_WALL2;

    var intent = {
      playerId: playerId,
      type: 'none',         // 'move', 'wall', 'claim', 'none'
      fromX: pos.x,
      fromY: pos.y,
      targetX: -1,
      targetY: -1,
      cellType: selfAgent   // what to place at target (agent or wall)
    };

    if (action >= ACTION_UP && action <= ACTION_RIGHT) {
      // Movement
      var d = action; // direction index 0-3
      var nx = pos.x + DIRECTIONS[d][1];
      var ny = pos.y + DIRECTIONS[d][0];
      if (this._inBounds(nx, ny)) {
        var cell = this._getCell(nx, ny);
        if (cell === CH_EMPTY || cell === selfWall) {
          intent.type = 'move';
          intent.targetX = nx;
          intent.targetY = ny;
          intent.cellType = selfAgent;
        }
      }
    } else if (action >= ACTION_WALL_UP && action <= ACTION_WALL_RIGHT) {
      // Wall placement
      var d = action - 4; // direction index 0-3
      var nx = pos.x + DIRECTIONS[d][1];
      var ny = pos.y + DIRECTIONS[d][0];
      if (this._inBounds(nx, ny)) {
        if (this._getCell(nx, ny) === CH_EMPTY) {
          intent.type = 'wall';
          intent.targetX = nx;
          intent.targetY = ny;
          intent.cellType = selfWall;
        }
      }
    } else if (action === ACTION_CLAIM) {
      intent.type = 'claim';
    }

    return intent;
  };

  /**
   * Applies two intents simultaneously, resolving conflicts.
   *
   * Conflict rules:
   *   - If both agents try to move to the same cell, neither moves.
   *   - If both try to place a wall in the same cell, neither wall is placed.
   *   - If one moves and the other places a wall in the same cell, neither succeeds.
   *   - No conflict if targets differ or either intent is 'claim'/'none'.
   */
  GridWarGame.prototype._applySimultaneous = function (intent1, intent2) {
    var hasTarget1 = (intent1.type === 'move' || intent1.type === 'wall');
    var hasTarget2 = (intent2.type === 'move' || intent2.type === 'wall');

    // Check for target collision
    var conflict = false;
    if (hasTarget1 && hasTarget2) {
      if (intent1.targetX === intent2.targetX && intent1.targetY === intent2.targetY) {
        conflict = true;
      }
    }

    // Also check: if player1 moves into player2's current position while player2 stays,
    // or vice versa. Movement into an occupied cell (by the other agent) is blocked.
    // But we need to handle the case where both try to swap positions.

    // Apply non-conflicting intents
    if (!conflict) {
      if (hasTarget1) {
        this._applyIntent(intent1);
      }
      if (hasTarget2) {
        this._applyIntent(intent2);
      }
    }
    // On conflict, both intents are discarded (neither player's action takes effect)
  };

  /**
   * Applies a single intent to the board.
   */
  GridWarGame.prototype._applyIntent = function (intent) {
    if (intent.type === 'move') {
      var pos = (intent.playerId === 1) ? this.player1Pos : this.player2Pos;
      var selfAgent = (intent.playerId === 1) ? CH_AGENT1 : CH_AGENT2;

      // Verify the target cell is still available (could have been taken by the
      // other player's non-conflicting action processed first - but since we check
      // conflicts above, this is a safety check).
      var targetCell = this._getCell(intent.targetX, intent.targetY);
      var selfWall = (intent.playerId === 1) ? CH_WALL1 : CH_WALL2;
      if (targetCell !== CH_EMPTY && targetCell !== selfWall) {
        return; // blocked, do nothing
      }

      // Vacate old position: leave it empty (agent moves away)
      this._setCell(pos.x, pos.y, CH_EMPTY);

      // Occupy new position
      this._setCell(intent.targetX, intent.targetY, selfAgent);

      // Update position reference
      pos.x = intent.targetX;
      pos.y = intent.targetY;

    } else if (intent.type === 'wall') {
      // Verify target is still empty
      if (this._getCell(intent.targetX, intent.targetY) !== CH_EMPTY) {
        return;
      }
      this._setCell(intent.targetX, intent.targetY, intent.cellType);
    }
  };

  /**
   * Process CLAIM actions by running flood-fill territory computation and
   * converting claimed empty regions to the claiming player's walls.
   *
   * This implements the "surround and capture" mechanic central to the
   * territorial strategy of the game.
   */
  GridWarGame.prototype._processClaims = function () {
    var size = this.gridSize;
    var visited = new Uint8Array(size * size); // 0 = unvisited

    for (var y = 0; y < size; y++) {
      for (var x = 0; x < size; x++) {
        if (visited[y * size + x] || this.grid[y * size + x] !== CH_EMPTY) {
          continue;
        }

        // BFS from this unvisited empty cell
        var result = this.floodFill(x, y, visited);

        // If the region is enclosed by exactly one player, claim it
        if (!result.touchesBoundary && result.boundedBy === 1) {
          this._claimRegion(result.cells, CH_WALL1);
        } else if (!result.touchesBoundary && result.boundedBy === 2) {
          this._claimRegion(result.cells, CH_WALL2);
        }
        // Contested (both players bound it) or open (touches boundary): unclaimed
      }
    }
  };

  /**
   * Converts all cells in a region to the given wall type (claiming territory).
   * @param {Array<{x: number, y: number}>} cells
   * @param {number} wallType  CH_WALL1 or CH_WALL2
   */
  GridWarGame.prototype._claimRegion = function (cells, wallType) {
    for (var i = 0; i < cells.length; i++) {
      this._setCell(cells[i].x, cells[i].y, wallType);
    }
  };

  // -- Territory computation --------------------------------------------------

  /**
   * Computes territory counts for both players.
   *
   * Territory for a player includes:
   *   - Cells occupied by the player's agent
   *   - Cells with the player's walls
   *   - Empty cells enclosed entirely by the player's walls/agent (via flood-fill)
   *
   * Uses BFS flood-fill from each unvisited empty cell to determine enclosure.
   *
   * @returns {{territory1: number, territory2: number, claimed1: number, claimed2: number}}
   */
  GridWarGame.prototype.computeTerritory = function () {
    if (this._territoryCache) {
      return this._territoryCache;
    }

    var size = this.gridSize;
    var territory1 = 0;
    var territory2 = 0;
    var claimed1 = 0; // empty cells enclosed by player 1
    var claimed2 = 0; // empty cells enclosed by player 2

    // Count direct ownership (agent cells and wall cells)
    for (var i = 0; i < size * size; i++) {
      var cell = this.grid[i];
      if (cell === CH_AGENT1 || cell === CH_WALL1) {
        territory1++;
      } else if (cell === CH_AGENT2 || cell === CH_WALL2) {
        territory2++;
      }
    }

    // Flood-fill to find enclosed empty regions
    var visited = new Uint8Array(size * size);

    for (var y = 0; y < size; y++) {
      for (var x = 0; x < size; x++) {
        if (visited[y * size + x] || this.grid[y * size + x] !== CH_EMPTY) {
          continue;
        }

        var result = this.floodFill(x, y, visited);

        // An enclosed region counts as territory for the bounding player
        if (!result.touchesBoundary && result.boundedBy === 1) {
          territory1 += result.cells.length;
          claimed1 += result.cells.length;
        } else if (!result.touchesBoundary && result.boundedBy === 2) {
          territory2 += result.cells.length;
          claimed2 += result.cells.length;
        }
      }
    }

    this._territoryCache = {
      territory1: territory1,
      territory2: territory2,
      claimed1: claimed1,
      claimed2: claimed2
    };

    return this._territoryCache;
  };

  /**
   * BFS flood fill from a starting empty cell.
   *
   * Explores all connected empty cells and tracks:
   *   - Whether the region touches the grid boundary (open region)
   *   - Which players' walls/agents border the region
   *
   * A region is "enclosed" by player i if:
   *   1. It does NOT touch the grid boundary
   *   2. Every non-empty neighbor belongs to player i
   *
   * @param {number} startX
   * @param {number} startY
   * @param {Uint8Array} visited  Shared visited array (mutated in place)
   * @returns {{cells: Array, touchesBoundary: boolean, boundedBy: number}}
   *   boundedBy: 0 = no walls adjacent, 1 = only player1, 2 = only player2, 3 = both (contested)
   */
  GridWarGame.prototype.floodFill = function (startX, startY, visited) {
    var size = this.gridSize;
    var cells = [];
    var touchesBoundary = false;
    var seenPlayer1 = false;
    var seenPlayer2 = false;

    // BFS queue (using array as queue; shift is O(n) but regions are small on a 10x10 board)
    var queue = [{ x: startX, y: startY }];
    visited[startY * size + startX] = 1;

    while (queue.length > 0) {
      var cur = queue.shift();
      cells.push(cur);

      // Check if this cell is on the grid boundary
      if (cur.x === 0 || cur.x === size - 1 || cur.y === 0 || cur.y === size - 1) {
        touchesBoundary = true;
      }

      // Explore 4-connected neighbors
      for (var d = 0; d < 4; d++) {
        var nx = cur.x + DIRECTIONS[d][1];
        var ny = cur.y + DIRECTIONS[d][0];

        if (!this._inBounds(nx, ny)) {
          // Out of bounds implies boundary (already handled by cell position check,
          // but this is defense-in-depth for edge cells whose neighbor is out of grid)
          touchesBoundary = true;
          continue;
        }

        var nIdx = ny * size + nx;

        if (visited[nIdx]) {
          continue;
        }

        var neighborCell = this.grid[nIdx];

        if (neighborCell === CH_EMPTY) {
          // Continue flood fill into this empty cell
          visited[nIdx] = 1;
          queue.push({ x: nx, y: ny });
        } else {
          // Non-empty neighbor: record which player it belongs to
          if (neighborCell === CH_AGENT1 || neighborCell === CH_WALL1) {
            seenPlayer1 = true;
          } else if (neighborCell === CH_AGENT2 || neighborCell === CH_WALL2) {
            seenPlayer2 = true;
          }
        }
      }
    }

    // Determine bounding: 0=none, 1=player1 only, 2=player2 only, 3=contested
    var boundedBy = 0;
    if (seenPlayer1 && !seenPlayer2) {
      boundedBy = 1;
    } else if (!seenPlayer1 && seenPlayer2) {
      boundedBy = 2;
    } else if (seenPlayer1 && seenPlayer2) {
      boundedBy = 3; // contested
    }

    return {
      cells: cells,
      touchesBoundary: touchesBoundary,
      boundedBy: boundedBy
    };
  };

  // -- Utility ----------------------------------------------------------------

  /**
   * Produces a string hash of the current state for use in tabular RL methods
   * (e.g., Q-learning, Monte Carlo tree search transposition tables).
   *
   * Format: grid values concatenated + positions + turn.
   * This is a perfect hash (bijective) for the state space.
   *
   * @returns {string}
   */
  GridWarGame.prototype.stateToKey = function () {
    // Using a compact representation: grid as base-5 digits would be ideal but
    // for a 10x10 grid, a simple string concatenation is fast enough and readable.
    var parts = [];
    for (var i = 0; i < this.grid.length; i++) {
      parts.push(this.grid[i]);
    }
    parts.push('|');
    parts.push(this.player1Pos.x, this.player1Pos.y);
    parts.push(this.player2Pos.x, this.player2Pos.y);
    parts.push(this.turn);
    return parts.join(',');
  };

  /**
   * Returns a human-readable string representation of the board for debugging.
   * @returns {string}
   */
  GridWarGame.prototype.toString = function () {
    var symbols = ['.', '1', '2', '#', '%'];
    // . = empty, 1 = agent1, 2 = agent2, # = wall1, % = wall2
    var lines = [];
    lines.push('Turn ' + this.turn + '/' + this.maxTurns);
    for (var y = 0; y < this.gridSize; y++) {
      var row = '';
      for (var x = 0; x < this.gridSize; x++) {
        row += symbols[this._getCell(x, y)] + ' ';
      }
      lines.push(row);
    }
    var terr = this.computeTerritory();
    lines.push('Territory: P1=' + terr.territory1 + ' P2=' + terr.territory2);
    return lines.join('\n');
  };

  // -- Export -----------------------------------------------------------------

  exports.GridWarGame = GridWarGame;

})(window.GridWar);
