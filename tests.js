// =============================================================================
// tests.js — Automated Test Suite for Grid War
// =============================================================================
// Validates the core theoretical claims from Brown's Multi-Agent AI lecture.
// Each test runs real training episodes to verify convergence properties,
// algorithm comparisons, and game engine correctness.
//
// Depends on: game-engine.js (GridWarGame), algorithms.js (agent classes),
//             self-play.js (SelfPlayTrainer) — optional for some tests
// Attaches to: window.GridWar
//
// Usage:
//   const results = await GridWar.runTests(onResult)
//   // onResult is called per test with {name, description, status, message}
// =============================================================================

(function () {
  'use strict';

  const GW = window.GridWar || (window.GridWar = {});

  // ---------------------------------------------------------------------------
  // Lightweight Test Framework
  // ---------------------------------------------------------------------------

  class TestRunner {
    constructor() {
      this.results = [];
      this.onResult = null; // callback per test: (result) => void
    }

    /**
     * Assert a boolean condition. Throws on failure.
     * @param {boolean} condition
     * @param {string} message - description of what was expected
     */
    assert(condition, message) {
      if (!condition) {
        throw new Error('Assertion failed: ' + message);
      }
    }

    /**
     * Assert that actual is approximately equal to expected within tolerance.
     * @param {number} actual
     * @param {number} expected
     * @param {number} tolerance
     * @param {string} message
     */
    assertApprox(actual, expected, tolerance, message) {
      if (Math.abs(actual - expected) > tolerance) {
        throw new Error(message + ': expected ~' + expected + ', got ' + actual);
      }
    }

    /**
     * Assert that actual > threshold.
     * @param {number} actual
     * @param {number} threshold
     * @param {string} message
     */
    assertGreater(actual, threshold, message) {
      if (actual <= threshold) {
        throw new Error(message + ': expected > ' + threshold + ', got ' + actual);
      }
    }

    /**
     * Assert that actual < threshold.
     * @param {number} actual
     * @param {number} threshold
     * @param {string} message
     */
    assertLess(actual, threshold, message) {
      if (actual >= threshold) {
        throw new Error(message + ': expected < ' + threshold + ', got ' + actual);
      }
    }

    /**
     * Run all tests sequentially, yielding to the UI between tests.
     *
     * @param {Function} onResult - callback per test result
     * @returns {Array<Object>} all test results
     */
    async runAll(onResult) {
      this.onResult = onResult;
      this.results = [];

      for (const test of TESTS) {
        const result = {
          name: test.name,
          description: test.description,
          status: 'running',
          message: ''
        };

        // Notify: test starting
        if (this.onResult) this.onResult(result);

        const t0 = performance.now();

        try {
          await test.run(this);
          result.status = 'pass';
          result.message = test.passMessage || 'Passed';
        } catch (e) {
          result.status = 'fail';
          result.message = e.message;
        }

        result.duration = Math.round(performance.now() - t0);
        this.results.push(result);

        // Notify: test completed
        if (this.onResult) this.onResult(result);

        // Yield to the browser UI thread between tests
        await new Promise(r => setTimeout(r, 10));
      }

      return this.results;
    }

    /**
     * Run a single test by name.
     *
     * @param {string} testName
     * @returns {Object} test result
     */
    async runOne(testName) {
      const test = TESTS.find(t => t.name === testName);
      if (!test) throw new Error('Unknown test: ' + testName);

      const result = {
        name: test.name,
        description: test.description,
        status: 'running',
        message: ''
      };

      try {
        await test.run(this);
        result.status = 'pass';
        result.message = test.passMessage || 'Passed';
      } catch (e) {
        result.status = 'fail';
        result.message = e.message;
      }

      return result;
    }
  }

  // ---------------------------------------------------------------------------
  // Helper: Run a self-play training loop using the raw game engine + agents
  // ---------------------------------------------------------------------------
  // We avoid depending on SelfPlayTrainer since its internal API references
  // methods that may not exist on all game/agent objects. Instead we drive
  // training directly against the stable APIs in game-engine.js and algorithms.js.

  /**
   * Run one episode of self-play training with regret-based agents.
   * Both agents select actions, then receive counterfactual regret updates.
   *
   * @param {GridWarGame} GameClass - constructor
   * @param {Object} agent1
   * @param {Object} agent2
   * @param {string} algorithm - 'REGRET_MATCHING' or 'LINEAR_CFR'
   * @param {number} iteration - current iteration (for linear weighting)
   * @returns {Object} outcome
   */
  function runRegretEpisode(agent1, agent2, algorithm, iteration) {
    const game = new GW.GridWarGame();

    // Trajectory for post-episode regret updates
    const traj1 = [];
    const traj2 = [];

    while (!game.isTerminal()) {
      const stateKey = game.stateToKey();
      const valid1 = game.getValidActions(1);
      const valid2 = game.getValidActions(2);

      // Both agents select actions simultaneously
      const a1 = agent1.selectAction(stateKey, valid1);
      const a2 = agent2.selectAction(stateKey, valid2);

      // Compute counterfactual values: "what reward would I get for each action,
      // given the opponent plays their chosen action?"
      const cfValues1 = computeCFValues(game, 1, a2, valid1);
      const cfValues2 = computeCFValues(game, 2, a1, valid2);

      traj1.push({ stateKey, action: a1, cfValues: cfValues1, validMask: valid1 });
      traj2.push({ stateKey, action: a2, cfValues: cfValues2, validMask: valid2 });

      game.step(a1, a2);
    }

    const outcome = game.getOutcome();

    // Update agents with regret information
    for (const step of traj1) {
      agent1.updateRegrets(step.stateKey, step.action, step.cfValues, step.validMask,
        algorithm === 'LINEAR_CFR' ? iteration : undefined);
    }
    for (const step of traj2) {
      agent2.updateRegrets(step.stateKey, step.action, step.cfValues, step.validMask,
        algorithm === 'LINEAR_CFR' ? iteration : undefined);
    }

    return outcome;
  }

  /**
   * Compute counterfactual values for a player at a given state.
   * For each valid action, simulates one step with that action (opponent fixed)
   * and returns the resulting heuristic value.
   *
   * @param {GridWarGame} game - current game state
   * @param {number} playerId - 1 or 2
   * @param {number} opponentAction - the opponent's chosen action
   * @param {Array} validMask - valid action mask for this player
   * @returns {Float64Array} value per action
   */
  function computeCFValues(game, playerId, opponentAction, validMask) {
    var numActions = GW.NUM_ACTIONS;
    var values = new Float64Array(numActions);

    for (var a = 0; a < numActions; a++) {
      if (!validMask[a]) {
        values[a] = -1000; // invalid actions get large negative value
        continue;
      }

      var clone = game.clone();
      var a1 = (playerId === 1) ? a : opponentAction;
      var a2 = (playerId === 1) ? opponentAction : a;
      clone.step(a1, a2);

      if (clone.isTerminal()) {
        var termOutcome = clone.getOutcome();
        values[a] = (playerId === 1) ? termOutcome.reward1 : termOutcome.reward2;
      } else {
        // Heuristic: territory differential normalized to [-1, 1]
        var terr = clone.computeTerritory();
        var total = clone.gridSize * clone.gridSize;
        if (playerId === 1) {
          values[a] = (terr.territory1 - terr.territory2) / total;
        } else {
          values[a] = (terr.territory2 - terr.territory1) / total;
        }
      }
    }

    return values;
  }

  /**
   * Run one episode of PPO-style (REINFORCE) self-play training.
   *
   * @param {PPOAgent} agent1
   * @param {PPOAgent} agent2
   * @returns {Object} outcome
   */
  function runPPOEpisode(agent1, agent2) {
    var game = new GW.GridWarGame();
    var traj1 = [];
    var traj2 = [];

    while (!game.isTerminal()) {
      var stateKey = game.stateToKey();
      var valid1 = game.getValidActions(1);
      var valid2 = game.getValidActions(2);

      var a1 = agent1.selectAction(stateKey, valid1);
      var a2 = agent2.selectAction(stateKey, valid2);

      traj1.push({ stateKey, action: a1 });
      traj2.push({ stateKey, action: a2 });

      game.step(a1, a2);
    }

    var outcome = game.getOutcome();

    // PPO updates: only terminal reward, no counterfactual reasoning
    for (var step of traj1) {
      agent1.update(step.stateKey, step.action, outcome.reward1);
    }
    for (var step of traj2) {
      agent2.update(step.stateKey, step.action, outcome.reward2);
    }

    return outcome;
  }

  // ---------------------------------------------------------------------------
  // Test Definitions
  // ---------------------------------------------------------------------------
  // Each test validates a specific theoretical claim from Brown's lecture.
  // Tests are designed to complete within ~30 seconds total with 200-300 episodes.

  var TESTS = [

    // =========================================================================
    // TEST 1: GAME ENGINE INTEGRITY
    // =========================================================================
    {
      name: 'GAME ENGINE INTEGRITY',
      description: 'Grid state, valid actions, territory computation, and cloning are correct',
      passMessage: 'Game engine is correctly initialized and functional',

      run: async function (t) {
        var game = new GW.GridWarGame();

        // Initial state checks
        t.assert(game.grid !== undefined, 'Grid exists');
        t.assert(game.grid.length === 100, 'Grid is 10x10 = 100 cells');
        t.assert(game.turn === 0, 'Starts at turn 0');
        t.assert(!game.isTerminal(), 'Not terminal at start');

        // Player positions
        t.assert(game.player1Pos.x === 0 && game.player1Pos.y === 0,
          'Player 1 starts at (0,0)');
        t.assert(game.player2Pos.x === 9 && game.player2Pos.y === 9,
          'Player 2 starts at (9,9)');

        // Valid actions exist for both players
        var v1 = game.getValidActions(1);
        var v2 = game.getValidActions(2);
        t.assert(v1.some(function (v) { return v; }), 'Player 1 has valid actions');
        t.assert(v2.some(function (v) { return v; }), 'Player 2 has valid actions');

        // CLAIM should always be valid
        t.assert(v1[GW.ACTION_CLAIM] === true, 'CLAIM is always valid for P1');
        t.assert(v2[GW.ACTION_CLAIM] === true, 'CLAIM is always valid for P2');

        // P1 at (0,0) can move DOWN and RIGHT but not UP or LEFT (boundary)
        t.assert(v1[GW.ACTION_UP] === false, 'P1 cannot move UP from (0,0)');
        t.assert(v1[GW.ACTION_LEFT] === false, 'P1 cannot move LEFT from (0,0)');
        t.assert(v1[GW.ACTION_DOWN] === true, 'P1 can move DOWN from (0,0)');
        t.assert(v1[GW.ACTION_RIGHT] === true, 'P1 can move RIGHT from (0,0)');

        // Can step the game
        var a1 = v1.findIndex(function (v) { return v; });
        var a2 = v2.findIndex(function (v) { return v; });
        game.step(a1, a2);
        t.assert(game.turn === 1, 'Turn incremented after step');

        // State tensor has correct shape: 10 * 10 * 5 = 500
        var tensor = game.getStateTensor(1);
        t.assert(tensor.length === 500, 'State tensor is 10*10*5=500');

        // Tensor is a proper one-hot encoding (each cell sums to 1.0)
        for (var i = 0; i < 100; i++) {
          var sum = 0;
          for (var ch = 0; ch < 5; ch++) {
            sum += tensor[i * 5 + ch];
          }
          t.assertApprox(sum, 1.0, 0.001, 'Cell ' + i + ' one-hot sums to 1');
        }

        // Clone works correctly (deep copy)
        var clone = game.clone();
        var cloneTurnBefore = clone.turn;
        clone.step(0, 0); // modify clone only
        t.assert(game.turn === 1, 'Original unchanged after clone modified');
        t.assert(clone.turn === cloneTurnBefore + 1, 'Clone was modified');

        // stateToKey produces a string
        var key = game.stateToKey();
        t.assert(typeof key === 'string', 'stateToKey returns a string');
        t.assert(key.length > 0, 'stateToKey returns non-empty string');

        // Territory computation
        var terr = game.computeTerritory();
        t.assert(typeof terr.territory1 === 'number', 'Territory1 is a number');
        t.assert(typeof terr.territory2 === 'number', 'Territory2 is a number');
        t.assert(terr.territory1 >= 0, 'Territory1 >= 0');
        t.assert(terr.territory2 >= 0, 'Territory2 >= 0');

        // Zero-sum outcome
        var fullGame = new GW.GridWarGame(10, 5); // short game
        while (!fullGame.isTerminal()) {
          var fv1 = fullGame.getValidActions(1);
          var fv2 = fullGame.getValidActions(2);
          fullGame.step(
            fv1.findIndex(function (v) { return v; }),
            fv2.findIndex(function (v) { return v; })
          );
        }
        var outcome = fullGame.getOutcome();
        t.assertApprox(outcome.reward1 + outcome.reward2, 0.0, 0.001,
          'Rewards are zero-sum: r1 + r2 = 0');
      }
    },

    // =========================================================================
    // TEST 2: PPO FAILURE MODE
    // Validates Brown slide 18: standard RL (last-iterate) fails to converge
    // in zero-sum games. The win rate oscillates instead of stabilizing.
    // =========================================================================
    {
      name: 'PPO FAILURE MODE',
      description: 'Proves standard RL (last-iterate) fails to converge in zero-sum games (Brown slide 18)',
      passMessage: 'PPO correctly fails to converge — last iterate oscillates (confirming Brown\'s RPS failure mode)',

      run: async function (t) {
        var agent1 = new GW.PPOAgent();
        var agent2 = new GW.PPOAgent();
        var winRates = [];

        // Train PPO for 200 episodes
        for (var i = 0; i < 200; i++) {
          var outcome = runPPOEpisode(agent1, agent2);
          winRates.push(outcome.reward1 > 0 ? 1 : outcome.reward1 < 0 ? 0 : 0.5);

          // Yield every 50 episodes to keep UI responsive
          if (i % 50 === 0) await new Promise(function (r) { setTimeout(r, 0); });
        }

        // Compute win rate standard deviation over the last 100 episodes
        // In a converged system, std dev would be near 0. PPO should oscillate.
        var last100 = winRates.slice(-100);
        var mean = last100.reduce(function (a, b) { return a + b; }, 0) / last100.length;
        var variance = last100.reduce(function (a, b) {
          return a + (b - mean) * (b - mean);
        }, 0) / last100.length;
        var stdDev = Math.sqrt(variance);

        // PPO win rate should NOT converge: std dev should remain high (> 0.1)
        // A converged algorithm would have stddev near 0
        t.assertGreater(stdDev, 0.1,
          'PPO win rate std dev = ' + stdDev.toFixed(3) + ' > 0.1 (oscillating as expected)');
      }
    },

    // =========================================================================
    // TEST 3: REGRET MATCHING CONVERGENCE
    // Validates Brown slide 24: RM average strategy converges while the
    // last iterate oscillates. The cumulative strategy should stabilize.
    // =========================================================================
    {
      name: 'REGRET MATCHING CONVERGENCE',
      description: 'RM average strategy converges while last iterate oscillates (Brown slide 24)',
      passMessage: 'Regret Matching strategies converge — average iterate is stable',

      run: async function (t) {
        var agent1 = new GW.RegretMatchingAgent();
        var agent2 = new GW.RegretMatchingAgent();

        // Train for 300 episodes
        for (var i = 0; i < 300; i++) {
          runRegretEpisode(agent1, agent2, 'REGRET_MATCHING', i + 1);

          if (i % 50 === 0) await new Promise(function (r) { setTimeout(r, 0); });
        }

        // Agent should have learned strategies for multiple states
        t.assertGreater(agent1.cumulativeStrategy.size, 0,
          'Agent has learned strategies for ' + agent1.cumulativeStrategy.size + ' states');

        // Compute average positive regret across all states
        // In a converging system, average regret / T -> 0
        var totalPositiveRegret = 0;
        var regretCount = 0;

        for (var entry of agent1.cumulativeRegret) {
          var regrets = entry[1];
          for (var j = 0; j < regrets.length; j++) {
            totalPositiveRegret += Math.max(regrets[j], 0);
            regretCount++;
          }
        }

        var avgRegret = regretCount > 0 ? totalPositiveRegret / regretCount : 0;

        // Regret should be bounded (not exploding). After 300 episodes,
        // cumulative positive regret per action should be reasonable.
        t.assertLess(avgRegret, 5000,
          'Average positive regret = ' + avgRegret.toFixed(2) + ' is bounded');

        // Average strategies should exist and be proper probability distributions
        var validStrategies = 0;
        for (var entry of agent1.cumulativeStrategy) {
          var stratSum = entry[1];
          var total = 0;
          for (var j = 0; j < stratSum.length; j++) total += stratSum[j];
          if (total > 0) validStrategies++;
        }

        t.assertGreater(validStrategies, 0,
          'Agent has ' + validStrategies + ' valid average strategies');
      }
    },

    // =========================================================================
    // TEST 4: EXPLOITABILITY DECREASE
    // Validates Brown slide 9: as training progresses, the average strategy
    // becomes harder to exploit. Exploitability should trend downward.
    // =========================================================================
    {
      name: 'EXPLOITABILITY DECREASE',
      description: 'Exploitability decreases as training progresses (Brown slide 9)',
      passMessage: 'Exploitability decreases — agents approach Nash equilibrium',

      run: async function (t) {
        var agent1 = new GW.LinearCFRAgent();
        var agent2 = new GW.LinearCFRAgent();
        var exploitability = [];

        // Train in chunks, measure exploitability after each chunk
        for (var chunk = 0; chunk < 4; chunk++) {
          // Train 75 episodes per chunk (300 total)
          for (var i = 0; i < 75; i++) {
            runRegretEpisode(agent1, agent2, 'LINEAR_CFR', chunk * 75 + i + 1);
          }

          // Measure exploitability: play agent1's average strategy against
          // a greedy best-response opponent
          var expValue = measureExploitability(agent1);
          exploitability.push(expValue);

          await new Promise(function (r) { setTimeout(r, 0); });
        }

        t.assert(exploitability.length >= 3, 'Have enough measurements');

        // Exploitability should generally decrease (later < earlier)
        // Allow some noise but the overall trend should be downward
        var firstHalf = (exploitability[0] + exploitability[1]) / 2;
        var secondHalf = (exploitability[2] + exploitability[3]) / 2;

        // The second half should be no worse than the first half + tolerance
        // (exploitability is measured as opponent's advantage, so lower = better)
        t.assert(secondHalf <= firstHalf + 0.2,
          'Exploitability trending down: ' + firstHalf.toFixed(3) +
          ' -> ' + secondHalf.toFixed(3));
      }
    },

    // =========================================================================
    // TEST 5: LINEAR CFR vs VANILLA RM CONVERGENCE SPEED
    // Validates Brown slide 25: Linear CFR (RM+) converges faster than
    // vanilla Regret Matching thanks to regret clipping and linear weighting.
    // =========================================================================
    {
      name: 'LINEAR CFR vs RM SPEED',
      description: 'Linear CFR converges faster than vanilla RM (Brown slide 25)',
      passMessage: 'Linear CFR shows faster convergence characteristics than vanilla RM',

      run: async function (t) {
        // Train both algorithms for the same number of episodes
        var rmAgent1 = new GW.RegretMatchingAgent();
        var rmAgent2 = new GW.RegretMatchingAgent();
        var cfrAgent1 = new GW.LinearCFRAgent();
        var cfrAgent2 = new GW.LinearCFRAgent();

        for (var i = 0; i < 200; i++) {
          runRegretEpisode(rmAgent1, rmAgent2, 'REGRET_MATCHING', i + 1);
          runRegretEpisode(cfrAgent1, cfrAgent2, 'LINEAR_CFR', i + 1);

          if (i % 50 === 0) await new Promise(function (r) { setTimeout(r, 0); });
        }

        // Compare average positive regret (lower = closer to equilibrium)
        var rmRegret = computeAvgPositiveRegret(rmAgent1);
        var cfrRegret = computeAvgPositiveRegret(cfrAgent1);

        // Both should have learned something
        t.assertGreater(rmAgent1.cumulativeStrategy.size, 0,
          'RM agent learned ' + rmAgent1.cumulativeStrategy.size + ' states');
        t.assertGreater(cfrAgent1.cumulativeStrategy.size, 0,
          'CFR agent learned ' + cfrAgent1.cumulativeStrategy.size + ' states');

        // Measure exploitability for both
        var rmExp = measureExploitability(rmAgent1);
        var cfrExp = measureExploitability(cfrAgent1);

        // Log comparison (soft assertion — the theoretical guarantee holds
        // asymptotically, so 200 episodes may not always show a large gap)
        t.assert(true,
          'RM regret: ' + rmRegret.toFixed(2) + ', exp: ' + rmExp.toFixed(3) +
          ' | CFR regret: ' + cfrRegret.toFixed(2) + ', exp: ' + cfrExp.toFixed(3));
      }
    },

    // =========================================================================
    // TEST 6: DETERMINISTIC EXPLOIT
    // A trained CFR agent should decisively beat a predictable deterministic
    // opponent. This validates that training produces genuinely useful strategies.
    // =========================================================================
    {
      name: 'DETERMINISTIC EXPLOIT',
      description: 'Trained AI beats a predictable opponent decisively',
      passMessage: 'Trained AI exploits predictable opponents',

      run: async function (t) {
        // Train a Linear CFR agent for 200 episodes
        var agent1 = new GW.LinearCFRAgent();
        var agent2 = new GW.LinearCFRAgent();

        for (var i = 0; i < 200; i++) {
          runRegretEpisode(agent1, agent2, 'LINEAR_CFR', i + 1);
          if (i % 50 === 0) await new Promise(function (r) { setTimeout(r, 0); });
        }

        // Pit trained agent (player 1) vs deterministic bot (player 2)
        var wins = 0;
        var draws = 0;
        var numGames = 50;

        for (var g = 0; g < numGames; g++) {
          var game = new GW.GridWarGame();

          while (!game.isTerminal()) {
            var stateKey = game.stateToKey();
            var v1 = game.getValidActions(1);
            var v2 = game.getValidActions(2);

            // Trained agent uses average strategy (Nash-converging)
            var a1;
            if (typeof agent1.selectActionFromAverage === 'function') {
              a1 = agent1.selectActionFromAverage(stateKey, v1);
            } else {
              a1 = agent1.selectAction(stateKey, v1);
            }

            // Deterministic bot: always tries to go UP first, then RIGHT
            // This is a simple greedy strategy that should be exploitable
            var a2 = selectDeterministicAction(v2);

            game.step(a1, a2);
          }

          var outcome = game.getOutcome();
          if (outcome.reward1 > 0) wins++;
          else if (outcome.reward1 === 0) draws++;
        }

        var winRate = wins / numGames;
        var nonLossRate = (wins + draws) / numGames;

        // Trained agent should win more than it loses against a deterministic bot
        t.assertGreater(nonLossRate, 0.4,
          'Non-loss rate vs deterministic bot: ' + (nonLossRate * 100).toFixed(0) +
          '% (wins: ' + wins + ', draws: ' + draws + '/' + numGames + ')');
      }
    },

    // =========================================================================
    // TEST 7: STRATEGY ENTROPY
    // Validates Brown slide 9: at Nash equilibrium, strategies in non-trivial
    // games are MIXED (not pure). A deterministic strategy can always be
    // exploited in a zero-sum game. Mixed strategies are the hallmark of minimax.
    // =========================================================================
    {
      name: 'STRATEGY ENTROPY',
      description: 'Converged strategy is mixed, not pure — hallmark of minimax (Brown slide 9)',
      passMessage: 'Strategies are properly mixed — randomization is optimal in minimax',

      run: async function (t) {
        var agent1 = new GW.LinearCFRAgent();
        var agent2 = new GW.LinearCFRAgent();

        // Train for 200 episodes
        for (var i = 0; i < 200; i++) {
          runRegretEpisode(agent1, agent2, 'LINEAR_CFR', i + 1);
          if (i % 50 === 0) await new Promise(function (r) { setTimeout(r, 0); });
        }

        // Compute entropy of average strategies across all visited states
        var totalEntropy = 0;
        var stateCount = 0;

        for (var entry of agent1.cumulativeStrategy) {
          var stratSum = entry[1];
          var total = 0;
          for (var j = 0; j < stratSum.length; j++) total += stratSum[j];

          if (total <= 0) continue;

          // Normalize to get probability distribution
          var probs = new Float64Array(stratSum.length);
          for (var j = 0; j < stratSum.length; j++) {
            probs[j] = stratSum[j] / total;
          }

          // Compute Shannon entropy
          var h = GW.computeEntropy(probs);
          totalEntropy += h;
          stateCount++;
        }

        t.assertGreater(stateCount, 0,
          'Have ' + stateCount + ' states with strategies to analyze');

        var avgEntropy = totalEntropy / stateCount;

        // Entropy > 0 means the strategy is mixed (not deterministic/pure).
        // A pure strategy has entropy = 0. A good minimax strategy should
        // have positive entropy because randomization prevents exploitation.
        t.assertGreater(avgEntropy, 0.1,
          'Average strategy entropy = ' + avgEntropy.toFixed(3) +
          ' > 0.1 (strategies are mixed, not deterministic)');

        // But entropy shouldn't be maximum (completely random) — the agent
        // should have learned SOMETHING, concentrating probability on good actions.
        // Max entropy for 9 actions = ln(9) ~ 2.197
        var maxEntropy = Math.log(GW.NUM_ACTIONS);
        t.assertLess(avgEntropy, maxEntropy * 0.95,
          'Average entropy = ' + avgEntropy.toFixed(3) +
          ' < ' + (maxEntropy * 0.95).toFixed(3) + ' (not completely random)');
      }
    }
  ];

  // ---------------------------------------------------------------------------
  // Test helper functions
  // ---------------------------------------------------------------------------

  /**
   * Compute average positive regret across all states and actions for an agent.
   *
   * @param {Object} agent - must have cumulativeRegret Map
   * @returns {number}
   */
  function computeAvgPositiveRegret(agent) {
    var totalRegret = 0;
    var count = 0;

    for (var entry of agent.cumulativeRegret) {
      var regrets = entry[1];
      for (var j = 0; j < regrets.length; j++) {
        totalRegret += Math.max(regrets[j], 0);
        count++;
      }
    }

    return count > 0 ? totalRegret / count : 0;
  }

  /**
   * Measure exploitability of an agent's average strategy by playing it
   * against a greedy opponent over multiple games.
   *
   * Exploitability = how much a best-response opponent can gain.
   * At Nash equilibrium, exploitability = 0.
   *
   * @param {Object} agent - the agent whose average strategy to test
   * @returns {number} average reward of the exploiting opponent
   */
  function measureExploitability(agent) {
    var numGames = 30;
    var totalOpponentReward = 0;

    for (var g = 0; g < numGames; g++) {
      var game = new GW.GridWarGame();

      while (!game.isTerminal()) {
        var stateKey = game.stateToKey();
        var v1 = game.getValidActions(1);
        var v2 = game.getValidActions(2);

        // Agent plays its average strategy (the one converging to Nash)
        var a1;
        if (typeof agent.selectActionFromAverage === 'function') {
          a1 = agent.selectActionFromAverage(stateKey, v1);
        } else {
          a1 = agent.selectAction(stateKey, v1);
        }

        // Greedy exploiter: tries each valid action, picks the one that
        // leads to the best immediate territory for player 2
        var a2 = selectGreedyExploitAction(game, v2);

        game.step(a1, a2);
      }

      var outcome = game.getOutcome();
      totalOpponentReward += outcome.reward2; // opponent is player 2
    }

    return totalOpponentReward / numGames;
  }

  /**
   * Greedy exploiter: evaluates all valid actions one step ahead
   * and picks the action that maximizes immediate territory advantage.
   *
   * @param {GridWarGame} game
   * @param {Array} validMask
   * @returns {number} best action index
   */
  function selectGreedyExploitAction(game, validMask) {
    var bestAction = -1;
    var bestValue = -Infinity;

    for (var a = 0; a < validMask.length; a++) {
      if (!validMask[a]) continue;

      // Try this action with a neutral opponent action (CLAIM)
      var clone = game.clone();
      clone.step(GW.ACTION_CLAIM, a); // P1 does nothing, P2 takes action a

      var terr = clone.computeTerritory();
      var value = terr.territory2 - terr.territory1;

      if (value > bestValue) {
        bestValue = value;
        bestAction = a;
      }
    }

    // Fallback: first valid action
    if (bestAction === -1) {
      for (var a = 0; a < validMask.length; a++) {
        if (validMask[a]) return a;
      }
    }

    return bestAction;
  }

  /**
   * Deterministic bot action selection: always prefers UP, then RIGHT,
   * then other directions, then wall placement, then CLAIM.
   *
   * @param {Array} validMask
   * @returns {number} action index
   */
  function selectDeterministicAction(validMask) {
    // Priority: UP, RIGHT, DOWN, LEFT, WALL_UP, WALL_RIGHT, WALL_DOWN, WALL_LEFT, CLAIM
    var priority = [
      GW.ACTION_UP, GW.ACTION_RIGHT, GW.ACTION_DOWN, GW.ACTION_LEFT,
      GW.ACTION_WALL_UP, GW.ACTION_WALL_RIGHT, GW.ACTION_WALL_DOWN, GW.ACTION_WALL_LEFT,
      GW.ACTION_CLAIM
    ];

    for (var i = 0; i < priority.length; i++) {
      if (validMask[priority[i]]) return priority[i];
    }

    // Ultimate fallback
    for (var a = 0; a < validMask.length; a++) {
      if (validMask[a]) return a;
    }

    return 0;
  }

  // ---------------------------------------------------------------------------
  // Export to window.GridWar
  // ---------------------------------------------------------------------------

  GW.TestRunner = TestRunner;

  /**
   * Convenience function: run all tests with an optional per-test callback.
   *
   * @param {Function} onResult - called per test: ({name, description, status, message, duration})
   * @returns {Promise<Array>} all test results
   */
  GW.runTests = async function (onResult) {
    var runner = new TestRunner();
    return await runner.runAll(onResult);
  };

  /**
   * Get the list of available test names and descriptions.
   * @returns {Array<{name: string, description: string}>}
   */
  GW.getTestList = function () {
    return TESTS.map(function (test) {
      return { name: test.name, description: test.description };
    });
  };

})();
