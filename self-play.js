// =============================================================================
// self-play.js — Self-Play Training Loop & Metrics for Grid War
// =============================================================================
// Depends on: game-engine.js (GridWarGame), algorithms.js (agent classes)
// Attaches to: window.GridWar
//
// Implements self-play training where two agents play Grid War against each
// other repeatedly, updating their strategies after each episode.
// =============================================================================

(function () {
  'use strict';

  const GW = window.GridWar || (window.GridWar = {});

  // ---------------------------------------------------------------------------
  // Utility helpers
  // ---------------------------------------------------------------------------

  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  function rollingAverage(arr, windowSize) {
    if (arr.length === 0) return 0;
    const start = Math.max(0, arr.length - windowSize);
    let sum = 0;
    for (let i = start; i < arr.length; i++) sum += arr[i];
    return sum / (arr.length - start);
  }

  // ---------------------------------------------------------------------------
  // MetricsTracker
  // ---------------------------------------------------------------------------

  class MetricsTracker {
    constructor() {
      this.outcomes = [];
      this.winRates = [];
      this.lastIterateWinRates = [];
      this.avgIterateWinRates = [];
      this.exploitability = [];
      this.strategyEntropy = [];
      this.avgRegret = [];
      this.territoryHistory = [];
      this.generationTimes = [];

      this._rawLastIterate = [];
      this._rawAvgIterate = [];
    }

    record(outcome, agent1, agent2, generation, elapsed, opts) {
      opts = opts || {};
      const WINDOW = 50;

      // Outcome
      const result = outcome.reward1 > 0 ? 1 : outcome.reward1 < 0 ? 0 : 0.5;
      this.outcomes.push(result);

      // Rolling win rate
      this.winRates.push(rollingAverage(this.outcomes, WINDOW));

      // Last-iterate vs average-iterate rolling win rates
      if (opts.lastIterateResult !== undefined) {
        this._rawLastIterate.push(opts.lastIterateResult);
      }
      if (opts.avgIterateResult !== undefined) {
        this._rawAvgIterate.push(opts.avgIterateResult);
      }

      // Rebuild rolling arrays
      this.lastIterateWinRates = this._buildRolling(this._rawLastIterate, WINDOW);
      this.avgIterateWinRates = this._buildRolling(this._rawAvgIterate, WINDOW);

      // Strategy entropy (from RM/CFR agents)
      if (typeof agent1.getMetrics === 'function') {
        const m = agent1.getMetrics();
        this.strategyEntropy.push(m.strategyEntropy || 0);
        this.avgRegret.push(m.avgRegret || 0);
      } else {
        this.strategyEntropy.push(0);
        this.avgRegret.push(0);
      }

      // Territory
      this.territoryHistory.push({
        p1: outcome.territory1 || 0,
        p2: outcome.territory2 || 0
      });

      // Timing
      this.generationTimes.push(elapsed);
    }

    _buildRolling(raw, windowSize) {
      const result = [];
      for (let i = 0; i < raw.length; i++) {
        const start = Math.max(0, i + 1 - windowSize);
        let s = 0;
        for (let j = start; j <= i; j++) s += raw[j];
        result.push(s / (i + 1 - start));
      }
      return result;
    }

    recordExploitability(value, generation) {
      this.exploitability.push({ generation: generation, value: value });
    }

    getChartData() {
      const generations = Array.from({ length: this.winRates.length }, function (_, i) { return i + 1; });

      return {
        exploitability: {
          labels: this.exploitability.map(function (e) { return e.generation; }),
          datasets: [{
            label: 'Exploitability',
            data: this.exploitability.map(function (e) { return e.value; }),
            borderColor: '#ffd700',
            backgroundColor: 'rgba(255, 215, 0, 0.1)',
            tension: 0.3,
            fill: true
          }]
        },

        winRates: {
          labels: generations,
          datasets: [
            {
              label: 'Training Win Rate',
              data: this.winRates,
              borderColor: '#3b82f6',
              tension: 0.3,
              borderWidth: 1.5
            },
            {
              label: 'Last-Iterate Win Rate',
              data: this.lastIterateWinRates,
              borderColor: '#ff4a6a',
              borderDash: [4, 4],
              tension: 0.3,
              borderWidth: 1.5
            },
            {
              label: 'Avg-Iterate Win Rate',
              data: this.avgIterateWinRates,
              borderColor: '#4a9eff',
              tension: 0.3,
              borderWidth: 2
            }
          ]
        },

        entropy: {
          labels: generations,
          datasets: [{
            label: 'Strategy Entropy',
            data: this.strategyEntropy,
            borderColor: '#00cc88',
            backgroundColor: 'rgba(0, 204, 136, 0.1)',
            tension: 0.3,
            fill: true
          }]
        },

        regret: {
          labels: generations,
          datasets: [{
            label: 'Avg Positive Regret',
            data: this.avgRegret,
            borderColor: '#ec4899',
            backgroundColor: 'rgba(236, 72, 153, 0.1)',
            tension: 0.3,
            fill: true
          }]
        },

        territory: {
          labels: generations,
          datasets: [
            {
              label: 'Player 1 Territory',
              data: this.territoryHistory.map(function (t) { return t.p1; }),
              borderColor: '#4a9eff',
              backgroundColor: 'rgba(74, 158, 255, 0.15)',
              tension: 0.3,
              fill: true
            },
            {
              label: 'Player 2 Territory',
              data: this.territoryHistory.map(function (t) { return t.p2; }),
              borderColor: '#ff4a6a',
              backgroundColor: 'rgba(255, 74, 106, 0.15)',
              tension: 0.3,
              fill: true
            }
          ]
        }
      };
    }
  }

  // ---------------------------------------------------------------------------
  // SelfPlayTrainer
  // ---------------------------------------------------------------------------

  class SelfPlayTrainer {
    constructor(algorithm) {
      this.algorithm = algorithm || 'LINEAR_CFR';
      this.agent1 = this.createAgent(this.algorithm);
      this.agent2 = this.createAgent(this.algorithm);
      this.metrics = new MetricsTracker();
      this.generation = 0;
    }

    createAgent(algorithm) {
      switch (algorithm) {
        case 'FICTITIOUS_PLAY': return new GW.FictitiousPlayAgent();
        case 'REGRET_MATCHING': return new GW.RegretMatchingAgent();
        case 'LINEAR_CFR':      return new GW.LinearCFRAgent();
        case 'PPO':             return new GW.PPOAgent();
        default: throw new Error('Unknown algorithm: ' + algorithm);
      }
    }

    async runEpisode() {
      var t0 = performance.now();
      var game = new GW.GridWarGame();
      var trajectory1 = [];
      var trajectory2 = [];

      // Play game to completion
      while (!game.isTerminal()) {
        var stateKey = game.stateToKey();
        var validMask1 = game.getValidActions(1); // player 1
        var validMask2 = game.getValidActions(2); // player 2

        // Both agents select simultaneously
        var action1 = this.agent1.selectAction(stateKey, validMask1);
        var action2 = this.agent2.selectAction(stateKey, validMask2);

        // Compute counterfactual values for RM/CFR
        var cfValues1 = null;
        var cfValues2 = null;
        if (this.algorithm !== 'PPO') {
          cfValues1 = this._computeCFValues(game, 1, action2, validMask1);
          cfValues2 = this._computeCFValues(game, 2, action1, validMask2);
        }

        trajectory1.push({ stateKey: stateKey, action: action1, validMask: validMask1, cfValues: cfValues1 });
        trajectory2.push({ stateKey: stateKey, action: action2, validMask: validMask2, cfValues: cfValues2 });

        game.step(action1, action2);
      }

      // Get outcome
      var outcome = game.getOutcome();
      outcome.finalState = game.getState();

      // Update agents
      this._updateAgents(trajectory1, trajectory2, outcome);
      this.generation++;

      // Probe win rates every 5 generations
      var lastIterateResult = 0.5;
      var avgIterateResult = 0.5;
      if (this.generation % 5 === 0) {
        lastIterateResult = this._probeWinRate('last');
        avgIterateResult = this._probeWinRate('average');
      } else if (this.metrics._rawLastIterate.length > 0) {
        lastIterateResult = this.metrics._rawLastIterate[this.metrics._rawLastIterate.length - 1];
        avgIterateResult = this.metrics._rawAvgIterate[this.metrics._rawAvgIterate.length - 1];
      }

      // Record metrics
      var elapsed = performance.now() - t0;
      this.metrics.record(outcome, this.agent1, this.agent2, this.generation, elapsed, {
        lastIterateResult: lastIterateResult,
        avgIterateResult: avgIterateResult
      });

      return outcome;
    }

    _computeCFValues(game, playerId, opponentAction, validMask) {
      var numActions = GW.NUM_ACTIONS;
      var values = new Float64Array(numActions);

      for (var a = 0; a < numActions; a++) {
        if (!validMask[a]) {
          values[a] = -1000;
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
          // Heuristic: territory differential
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

    _updateAgents(trajectory1, trajectory2, outcome) {
      switch (this.algorithm) {
        case 'FICTITIOUS_PLAY':
          this._updateFictitiousPlay(trajectory1, trajectory2);
          break;
        case 'REGRET_MATCHING':
          this._updateRegretBased(trajectory1, trajectory2);
          break;
        case 'LINEAR_CFR':
          this._updateRegretBased(trajectory1, trajectory2);
          break;
        case 'PPO':
          this._updatePPO(trajectory1, trajectory2, outcome);
          break;
      }
    }

    _updateFictitiousPlay(trajectory1, trajectory2) {
      for (var i = 0; i < trajectory1.length; i++) {
        var step1 = trajectory1[i];
        var step2 = trajectory2[i];
        // Each agent updates its own average strategy
        this.agent1.update(step1.stateKey, step1.action, step1.validMask);
        this.agent2.update(step2.stateKey, step2.action, step2.validMask);
      }
    }

    _updateRegretBased(trajectory1, trajectory2) {
      var isLinearCFR = this.algorithm === 'LINEAR_CFR';

      for (var i = 0; i < trajectory1.length; i++) {
        var step1 = trajectory1[i];
        if (step1.cfValues) {
          if (isLinearCFR) {
            // LinearCFRAgent.updateRegrets(stateKey, action, actionValues, validMask, t)
            this.agent1.updateRegrets(step1.stateKey, step1.action, step1.cfValues, step1.validMask, this.generation + 1);
          } else {
            // RegretMatchingAgent.updateRegrets(stateKey, action, actionValues, validMask)
            this.agent1.updateRegrets(step1.stateKey, step1.action, step1.cfValues, step1.validMask);
          }
        }

        var step2 = trajectory2[i];
        if (step2.cfValues) {
          if (isLinearCFR) {
            this.agent2.updateRegrets(step2.stateKey, step2.action, step2.cfValues, step2.validMask, this.generation + 1);
          } else {
            this.agent2.updateRegrets(step2.stateKey, step2.action, step2.cfValues, step2.validMask);
          }
        }
      }
    }

    _updatePPO(trajectory1, trajectory2, outcome) {
      // PPO: REINFORCE with terminal reward only (no counterfactual reasoning)
      for (var i = 0; i < trajectory1.length; i++) {
        this.agent1.update(trajectory1[i].stateKey, trajectory1[i].action, outcome.reward1);
      }
      for (var i = 0; i < trajectory2.length; i++) {
        this.agent2.update(trajectory2[i].stateKey, trajectory2[i].action, outcome.reward2);
      }
    }

    _probeWinRate(strategyType) {
      try {
        var game = new GW.GridWarGame();

        while (!game.isTerminal()) {
          var stateKey = game.stateToKey();
          var mask1 = game.getValidActions(1);
          var mask2 = game.getValidActions(2);

          var a1, a2;
          if (strategyType === 'last') {
            a1 = this.agent1.selectAction(stateKey, mask1);
            a2 = this.agent2.selectAction(stateKey, mask2);
          } else {
            // Average strategy — this should converge to Nash
            a1 = (typeof this.agent1.selectActionFromAverage === 'function')
              ? this.agent1.selectActionFromAverage(stateKey, mask1)
              : this.agent1.selectAction(stateKey, mask1);
            a2 = (typeof this.agent2.selectActionFromAverage === 'function')
              ? this.agent2.selectActionFromAverage(stateKey, mask2)
              : this.agent2.selectAction(stateKey, mask2);
          }

          game.step(a1, a2);
        }

        var out = game.getOutcome();
        return out.reward1 > 0 ? 1 : out.reward1 < 0 ? 0 : 0.5;
      } catch (e) {
        return 0.5;
      }
    }

    async computeExploitability() {
      var NUM_EVAL_GAMES = 50;
      var totalBRReward = 0;

      for (var i = 0; i < NUM_EVAL_GAMES; i++) {
        var game = new GW.GridWarGame();

        while (!game.isTerminal()) {
          var stateKey = game.stateToKey();
          var mask1 = game.getValidActions(1);
          var mask2 = game.getValidActions(2);

          // Agent1 plays its average strategy
          var a1 = (typeof this.agent1.selectActionFromAverage === 'function')
            ? this.agent1.selectActionFromAverage(stateKey, mask1)
            : this.agent1.selectAction(stateKey, mask1);

          // Greedy exploiter for player 2
          var a2 = this._selectGreedyExploit(game, mask2);

          game.step(a1, a2);
        }

        var outcome = game.getOutcome();
        totalBRReward += outcome.reward2;

        if (i % 10 === 0) await delay(0);
      }

      return totalBRReward / NUM_EVAL_GAMES;
    }

    _selectGreedyExploit(game, validMask) {
      var bestAction = -1;
      var bestValue = -Infinity;

      for (var a = 0; a < validMask.length; a++) {
        if (!validMask[a]) continue;

        var clone = game.clone();
        clone.step(GW.ACTION_CLAIM, a); // P1 does nothing, P2 takes action
        var terr = clone.computeTerritory();
        var value = terr.territory2 - terr.territory1;

        if (value > bestValue) {
          bestValue = value;
          bestAction = a;
        }
      }

      if (bestAction === -1) {
        for (var a = 0; a < validMask.length; a++) {
          if (validMask[a]) return a;
        }
      }
      return bestAction;
    }

    getMetrics() {
      return this.metrics.getChartData();
    }
  }

  // ---------------------------------------------------------------------------
  // AlgorithmRace
  // ---------------------------------------------------------------------------

  class AlgorithmRace {
    constructor() {
      this.trainers = {
        'FICTITIOUS_PLAY': new SelfPlayTrainer('FICTITIOUS_PLAY'),
        'REGRET_MATCHING': new SelfPlayTrainer('REGRET_MATCHING'),
        'LINEAR_CFR': new SelfPlayTrainer('LINEAR_CFR')
      };
      this.generation = 0;
    }

    async runStep() {
      var results = {};
      for (var name in this.trainers) {
        if (this.trainers.hasOwnProperty(name)) {
          results[name] = await this.trainers[name].runEpisode();
        }
      }
      this.generation++;
      return results;
    }

    getComparativeMetrics() {
      var comparison = {};
      for (var name in this.trainers) {
        if (!this.trainers.hasOwnProperty(name)) continue;
        var trainer = this.trainers[name];
        var exp = trainer.metrics.exploitability;
        comparison[name] = {
          generation: trainer.generation,
          exploitability: exp.length > 0 ? exp[exp.length - 1].value : null,
          exploitabilityHistory: exp,
          winRate: trainer.metrics.winRates.length > 0
            ? trainer.metrics.winRates[trainer.metrics.winRates.length - 1]
            : 0.5
        };
      }
      return comparison;
    }

    getExploitabilityChart() {
      var colors = {
        'FICTITIOUS_PLAY': '#f59e0b',
        'REGRET_MATCHING': '#3b82f6',
        'LINEAR_CFR': '#10b981'
      };

      var datasets = [];
      for (var name in this.trainers) {
        if (!this.trainers.hasOwnProperty(name)) continue;
        datasets.push({
          label: name.replace(/_/g, ' '),
          data: this.trainers[name].metrics.exploitability.map(function (e) {
            return { x: e.generation, y: e.value };
          }),
          borderColor: colors[name],
          tension: 0.3,
          borderWidth: 2,
          pointRadius: 2
        });
      }

      return { datasets: datasets };
    }
  }

  // ---------------------------------------------------------------------------
  // TrainingController
  // ---------------------------------------------------------------------------

  class TrainingController {
    constructor() {
      this.isRunning = false;
      this.isPaused = false;
      this.speed = 5;
      this.currentTrainer = null;
      this.currentRace = null;
      this.generation = 0;
      this.onUpdate = null;
      this._stopRequested = false;
    }

    async startTraining(algorithm, onUpdate) {
      this.stop();
      await delay(10);

      this.isRunning = true;
      this.isPaused = false;
      this._stopRequested = false;
      this.onUpdate = onUpdate;
      this.generation = 0;
      this.currentTrainer = new SelfPlayTrainer(algorithm);
      this.currentRace = null;

      while (!this._stopRequested) {
        if (this.isPaused) {
          await delay(100);
          continue;
        }

        var outcome = await this.currentTrainer.runEpisode();
        this.generation++;

        // Exploitability check every 50 generations
        if (this.generation % 50 === 0) {
          var exp = await this.currentTrainer.computeExploitability();
          this.currentTrainer.metrics.recordExploitability(exp, this.generation);
        }

        if (this.onUpdate) {
          this.onUpdate({
            generation: this.generation,
            algorithm: algorithm,
            metrics: this.currentTrainer.getMetrics(),
            lastOutcome: outcome,
            isRace: false
          });
        }

        var delayMs = Math.max(0, 100 - this.speed * 10);
        await delay(delayMs);
      }

      this.isRunning = false;
    }

    async startRace(onUpdate) {
      this.stop();
      await delay(10);

      this.isRunning = true;
      this.isPaused = false;
      this._stopRequested = false;
      this.onUpdate = onUpdate;
      this.generation = 0;
      this.currentRace = new AlgorithmRace();
      this.currentTrainer = null;

      while (!this._stopRequested) {
        if (this.isPaused) {
          await delay(100);
          continue;
        }

        var results = await this.currentRace.runStep();
        this.generation++;

        if (this.generation % 50 === 0) {
          for (var name in this.currentRace.trainers) {
            if (!this.currentRace.trainers.hasOwnProperty(name)) continue;
            var exp = await this.currentRace.trainers[name].computeExploitability();
            this.currentRace.trainers[name].metrics.recordExploitability(exp, this.generation);
            await delay(0);
          }
        }

        if (this.onUpdate) {
          this.onUpdate({
            generation: this.generation,
            algorithm: 'RACE',
            comparative: this.currentRace.getComparativeMetrics(),
            exploitabilityChart: this.currentRace.getExploitabilityChart(),
            results: results,
            isRace: true
          });
        }

        var delayMs = Math.max(0, 100 - this.speed * 10);
        await delay(delayMs);
      }

      this.isRunning = false;
    }

    pause() { this.isPaused = true; }
    resume() { this.isPaused = false; }

    stop() {
      this._stopRequested = true;
      this.isRunning = false;
      this.isPaused = false;
    }

    setSpeed(s) {
      this.speed = Math.max(1, Math.min(10, s));
    }
  }

  // ---------------------------------------------------------------------------
  // Exports
  // ---------------------------------------------------------------------------

  GW.SelfPlayTrainer = SelfPlayTrainer;
  GW.MetricsTracker = MetricsTracker;
  GW.AlgorithmRace = AlgorithmRace;
  GW.TrainingController = TrainingController;
  GW.controller = new TrainingController();

})();
