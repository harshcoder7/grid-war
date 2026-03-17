/**
 * algorithms.js — Core Game-Theoretic Algorithms for Grid War
 *
 * Based on Brown's Multi-Agent AI lecture (Berkeley 2025).
 * Implements Fictitious Play, Regret Matching, Linear CFR (RM+),
 * a PPO-like agent (intentional failure mode), and utility bots.
 *
 * KEY INSIGHT (the whole point of the lecture):
 *   The AVERAGE strategy across all iterations converges to a Nash equilibrium.
 *   The LAST iterate does NOT converge in general-sum or zero-sum games.
 *   PPO optimizes the last iterate, which is why it cycles instead of converging.
 *
 * Depends on game-engine.js being loaded first (provides window.GridWar).
 */

(function () {
  'use strict';

  const GW = window.GridWar || (window.GridWar = {});

  // ─────────────────────────────────────────────────────────────
  // Utility Functions
  // ─────────────────────────────────────────────────────────────

  /**
   * Returns a uniform distribution over valid actions.
   * @param {Uint8Array|Array<number>} validMask - 1 if action is valid, 0 otherwise
   * @returns {Float64Array} probability distribution
   */
  function uniformDist(validMask) {
    const n = validMask.length;
    const dist = new Float64Array(n);
    let count = 0;
    for (let i = 0; i < n; i++) {
      if (validMask[i]) count++;
    }
    if (count === 0) return dist; // degenerate: no valid actions
    const p = 1.0 / count;
    for (let i = 0; i < n; i++) {
      if (validMask[i]) dist[i] = p;
    }
    return dist;
  }

  /**
   * Samples an action index from a probability distribution.
   * Uses the inverse-CDF method for numerical stability.
   * @param {Float64Array} probs - probability distribution (must sum to ~1)
   * @returns {number} sampled action index
   */
  function sampleFromDistribution(probs) {
    const r = Math.random();
    let cumulative = 0.0;
    for (let i = 0; i < probs.length; i++) {
      cumulative += probs[i];
      if (r < cumulative) return i;
    }
    // Floating-point fallback: return last action with nonzero probability
    for (let i = probs.length - 1; i >= 0; i--) {
      if (probs[i] > 0) return i;
    }
    return 0;
  }

  /**
   * Shannon entropy: H(p) = -sum_i p_i * ln(p_i)
   * Measures how "spread out" a strategy is.
   * Uniform strategy -> max entropy; pure strategy -> 0.
   * @param {Float64Array} probs
   * @returns {number}
   */
  function computeEntropy(probs) {
    let h = 0.0;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] > 1e-15) {
        h -= probs[i] * Math.log(probs[i]);
      }
    }
    return h;
  }

  /**
   * Masked softmax: exp(logits) / Z, zeroing out invalid actions.
   * Subtracts max for numerical stability (log-sum-exp trick).
   * @param {Float64Array} logits
   * @param {Uint8Array|Array<number>} mask - 1 if valid, 0 otherwise
   * @returns {Float64Array}
   */
  function softmax(logits, mask) {
    const n = logits.length;
    const result = new Float64Array(n);

    // Find max valid logit for numerical stability
    let maxLogit = -Infinity;
    for (let i = 0; i < n; i++) {
      if (mask[i] && logits[i] > maxLogit) {
        maxLogit = logits[i];
      }
    }

    if (maxLogit === -Infinity) return uniformDist(mask); // no valid actions

    // Compute exp(logit - max) for valid actions
    let sumExp = 0.0;
    for (let i = 0; i < n; i++) {
      if (mask[i]) {
        result[i] = Math.exp(logits[i] - maxLogit);
        sumExp += result[i];
      }
    }

    // Normalize
    if (sumExp > 0) {
      for (let i = 0; i < n; i++) {
        result[i] /= sumExp;
      }
    }

    return result;
  }

  // ─────────────────────────────────────────────────────────────
  // Algorithm 1: Fictitious Play (Brown, 1951)
  // ─────────────────────────────────────────────────────────────
  //
  // The oldest game-theoretic learning algorithm.
  //
  // Each player maintains a belief about the opponent's average strategy
  // (empirical frequency of past actions), then plays a best response
  // to that belief. The AVERAGE of each player's strategies over time
  // converges to a Nash equilibrium in two-player zero-sum games
  // (Robinson 1951).
  //
  // Convergence rate: O(1/sqrt(T)) in general, O(1/T) for certain
  // game structures.
  // ─────────────────────────────────────────────────────────────

  class FictitiousPlayAgent {
    /**
     * @param {number} numActions - number of possible actions (default 9 for 3x3 grid moves)
     */
    constructor(numActions = 9) {
      this.numActions = numActions;

      // Average strategy per state: the empirical frequency of actions played.
      // This is what converges to Nash.
      // Map<stateKey, Float64Array>
      this.averageStrategy = new Map();

      // Iteration count per state (needed for incremental average update)
      // Map<stateKey, number>
      this.iterationCount = new Map();

      // Exploration rate: starts at 0.1, decays over time.
      // Ensures all actions are tried, critical for convergence in practice.
      this.epsilonBase = 0.1;
    }

    /**
     * Get the current exploration rate (decays with total updates).
     * @returns {number}
     */
    _getEpsilon() {
      // Total iterations across all states
      let total = 0;
      for (const v of this.iterationCount.values()) total += v;
      // Decay: epsilon = base / (1 + sqrt(total / 100))
      return this.epsilonBase / (1.0 + Math.sqrt(total / 100));
    }

    /**
     * Initialize average strategy for a new state to uniform.
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     */
    _ensureState(stateKey, validMask) {
      if (!this.averageStrategy.has(stateKey)) {
        this.averageStrategy.set(stateKey, uniformDist(validMask));
        this.iterationCount.set(stateKey, 0);
      }
    }

    /**
     * Select action via best response to opponent's average strategy,
     * with epsilon-greedy exploration.
     *
     * Best response: play the action with highest expected value
     * assuming the opponent plays their average strategy.
     * In practice for self-play, we use the stored average strategy
     * as a proxy for the opponent's behavior.
     *
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {number} action index
     */
    selectAction(stateKey, validMask) {
      this._ensureState(stateKey, validMask);

      const epsilon = this._getEpsilon();

      // Epsilon-greedy: with probability epsilon, explore uniformly
      if (Math.random() < epsilon) {
        return sampleFromDistribution(uniformDist(validMask));
      }

      // Best response: pick the action with highest weight in average strategy.
      // In a full implementation with a game tree, we would compute expected
      // utility against the opponent's average strategy. Here we use the
      // average strategy directly as a heuristic for "what has worked."
      const avg = this.averageStrategy.get(stateKey);
      let bestAction = -1;
      let bestValue = -Infinity;
      for (let i = 0; i < this.numActions; i++) {
        if (validMask[i] && avg[i] > bestValue) {
          bestValue = avg[i];
          bestAction = i;
        }
      }

      // Fallback: if no valid action found (shouldn't happen), random
      if (bestAction === -1) {
        return sampleFromDistribution(uniformDist(validMask));
      }

      return bestAction;
    }

    /**
     * Update the running average strategy after playing an action.
     *
     * Incremental average formula:
     *   sigma_bar^{t+1} = (t * sigma_bar^t + sigma^{t+1}) / (t + 1)
     *
     * where sigma^{t+1} is the indicator vector for the action just played
     * (pure best response). Over time, sigma_bar converges to Nash.
     *
     * @param {string} stateKey
     * @param {number} action - the action that was played
     * @param {Uint8Array|Array<number>} validMask
     */
    update(stateKey, action, validMask) {
      this._ensureState(stateKey, validMask);

      const t = this.iterationCount.get(stateKey);
      const avg = this.averageStrategy.get(stateKey);

      // sigma^{t+1} is a pure strategy (indicator on the chosen action)
      // Incremental update: avg = (t * avg + indicator) / (t + 1)
      const tNext = t + 1;
      for (let i = 0; i < this.numActions; i++) {
        if (i === action) {
          avg[i] = (t * avg[i] + 1.0) / tNext;
        } else {
          avg[i] = (t * avg[i]) / tNext;
        }
      }

      this.iterationCount.set(stateKey, tNext);
    }

    /**
     * Returns the Nash-converging average strategy for a state.
     * @param {string} stateKey
     * @returns {Float64Array|null}
     */
    getAverageStrategy(stateKey) {
      if (!this.averageStrategy.has(stateKey)) return null;
      // Return a copy to prevent external mutation
      return new Float64Array(this.averageStrategy.get(stateKey));
    }

    /**
     * Sample from the average strategy (for evaluation / play).
     * This is how you should deploy a trained FP agent.
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {number}
     */
    selectActionFromAverage(stateKey, validMask) {
      this._ensureState(stateKey, validMask);

      const avg = this.averageStrategy.get(stateKey);

      // Mask and renormalize
      const masked = new Float64Array(this.numActions);
      let sum = 0.0;
      for (let i = 0; i < this.numActions; i++) {
        if (validMask[i]) {
          masked[i] = avg[i];
          sum += avg[i];
        }
      }

      if (sum < 1e-15) return sampleFromDistribution(uniformDist(validMask));

      for (let i = 0; i < this.numActions; i++) {
        masked[i] /= sum;
      }

      return sampleFromDistribution(masked);
    }

    /**
     * Deep copy for checkpointing.
     * @returns {FictitiousPlayAgent}
     */
    clone() {
      const copy = new FictitiousPlayAgent(this.numActions);
      copy.epsilonBase = this.epsilonBase;
      for (const [key, val] of this.averageStrategy.entries()) {
        copy.averageStrategy.set(key, new Float64Array(val));
      }
      for (const [key, val] of this.iterationCount.entries()) {
        copy.iterationCount.set(key, val);
      }
      return copy;
    }
  }

  // ─────────────────────────────────────────────────────────────
  // Algorithm 2: Regret Matching (Hart & Mas-Colell, 2000)
  // ─────────────────────────────────────────────────────────────
  //
  // Each player tracks "regret" for not having played each action:
  //   r^t(a) = u(a, sigma_{-i}) - u(sigma_i, sigma_{-i})
  //
  // Cumulative regret: R^T(a) = sum_{t=1}^{T} r^t(a)
  //
  // The next-iteration strategy is proportional to positive regrets:
  //   sigma^{T+1}(a) = R_+(a) / sum_a' R_+(a')
  //
  // where R_+(a) = max(R(a), 0).
  //
  // Blackwell's approachability theorem guarantees that the AVERAGE
  // strategy converges to a Nash equilibrium at rate O(1/sqrt(T)).
  //
  // This is the foundation of all modern poker AI (Libratus, Pluribus).
  // ─────────────────────────────────────────────────────────────

  class RegretMatchingAgent {
    /**
     * @param {number} numActions
     */
    constructor(numActions = 9) {
      this.numActions = numActions;

      // Cumulative regret per state: R^T(a) = sum of instantaneous regrets
      // Map<stateKey, Float64Array>
      this.cumulativeRegret = new Map();

      // Cumulative strategy (sum of strategies played, for computing average)
      // sigma_bar = strategySum / sum(strategySum)
      // Map<stateKey, Float64Array>
      this.cumulativeStrategy = new Map();

      // Global iteration counter (for metrics and weighting)
      this.iteration = 0;
    }

    /**
     * Initialize regret and strategy tables for a new state.
     * @param {string} stateKey
     */
    _ensureState(stateKey) {
      if (!this.cumulativeRegret.has(stateKey)) {
        this.cumulativeRegret.set(stateKey, new Float64Array(this.numActions));
        this.cumulativeStrategy.set(stateKey, new Float64Array(this.numActions));
      }
    }

    /**
     * Compute the current strategy from regret matching.
     *
     * sigma(a) = R_+(a) / sum_{a'} R_+(a')
     *
     * where R_+(a) = max(R^T(a), 0).
     *
     * If all regrets are non-positive, play uniformly over valid actions.
     * This ensures exploration and handles the initial state.
     *
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {Float64Array} current strategy (probability distribution)
     */
    getStrategy(stateKey, validMask) {
      this._ensureState(stateKey);

      const regrets = this.cumulativeRegret.get(stateKey);
      const strategy = new Float64Array(this.numActions);

      // Compute R_+(a) for valid actions
      let positiveSum = 0.0;
      for (let i = 0; i < this.numActions; i++) {
        if (validMask[i]) {
          const rPlus = Math.max(regrets[i], 0.0);
          strategy[i] = rPlus;
          positiveSum += rPlus;
        }
      }

      // Normalize or fall back to uniform
      if (positiveSum > 1e-15) {
        for (let i = 0; i < this.numActions; i++) {
          strategy[i] /= positiveSum;
        }
      } else {
        // All regrets <= 0: uniform over valid actions
        return uniformDist(validMask);
      }

      return strategy;
    }

    /**
     * Select an action by sampling from the current regret-matched strategy.
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {number}
     */
    selectAction(stateKey, validMask) {
      const strategy = this.getStrategy(stateKey, validMask);
      return sampleFromDistribution(strategy);
    }

    /**
     * Update cumulative regrets after observing action values.
     *
     * Instantaneous regret for action a:
     *   r^t(a) = u(a, sigma_{-i}) - u(sigma_i, sigma_{-i})
     *          = actionValues[a] - actionValues[playedAction]
     *
     * (Since u(sigma_i, sigma_{-i}) is the value we actually got,
     *  which equals actionValues[playedAction] when the opponent's
     *  strategy is fixed.)
     *
     * Cumulative regret update:
     *   R^{T+1}(a) = R^T(a) + r^t(a)
     *
     * Also accumulate the current strategy for average computation.
     *
     * @param {string} stateKey
     * @param {number} action - action that was actually played
     * @param {Float64Array|Array<number>} actionValues - utility of each action
     * @param {Uint8Array|Array<number>} validMask
     */
    updateRegrets(stateKey, action, actionValues, validMask) {
      this._ensureState(stateKey);

      const regrets = this.cumulativeRegret.get(stateKey);
      const strategySum = this.cumulativeStrategy.get(stateKey);

      // Value we actually received
      const playedValue = actionValues[action];

      // Get current strategy (before update) for strategy accumulation
      const currentStrategy = this.getStrategy(stateKey, validMask);

      // Update cumulative regret for each valid action
      for (let i = 0; i < this.numActions; i++) {
        if (validMask[i]) {
          // Instantaneous regret: how much better action i would have been
          const instantRegret = actionValues[i] - playedValue;
          regrets[i] += instantRegret;
        }
      }

      // Accumulate strategy for computing the average strategy later.
      // The average strategy (not the current one!) converges to Nash.
      for (let i = 0; i < this.numActions; i++) {
        strategySum[i] += currentStrategy[i];
      }

      this.iteration++;
    }

    /**
     * Returns the average strategy, which converges to Nash equilibrium.
     *
     * sigma_bar = strategySum / sum(strategySum)
     *
     * THIS is what you deploy. NOT the current regret-matched strategy.
     *
     * @param {string} stateKey
     * @returns {Float64Array|null}
     */
    getAverageStrategy(stateKey) {
      if (!this.cumulativeStrategy.has(stateKey)) return null;

      const strategySum = this.cumulativeStrategy.get(stateKey);
      const avg = new Float64Array(this.numActions);

      let total = 0.0;
      for (let i = 0; i < this.numActions; i++) {
        total += strategySum[i];
      }

      if (total < 1e-15) return null;

      for (let i = 0; i < this.numActions; i++) {
        avg[i] = strategySum[i] / total;
      }

      return avg;
    }

    /**
     * Sample from the average strategy for evaluation/deployment.
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {number}
     */
    selectActionFromAverage(stateKey, validMask) {
      const avg = this.getAverageStrategy(stateKey);

      if (!avg) return sampleFromDistribution(uniformDist(validMask));

      // Mask and renormalize
      const masked = new Float64Array(this.numActions);
      let sum = 0.0;
      for (let i = 0; i < this.numActions; i++) {
        if (validMask[i]) {
          masked[i] = avg[i];
          sum += avg[i];
        }
      }

      if (sum < 1e-15) return sampleFromDistribution(uniformDist(validMask));

      for (let i = 0; i < this.numActions; i++) {
        masked[i] /= sum;
      }

      return sampleFromDistribution(masked);
    }

    /**
     * Diagnostic metrics for monitoring convergence.
     * @returns {{avgRegret: number, maxRegret: number, strategyEntropy: number}}
     */
    getMetrics() {
      let totalRegret = 0.0;
      let maxRegret = -Infinity;
      let totalEntropy = 0.0;
      let stateCount = 0;

      for (const [stateKey, regrets] of this.cumulativeRegret.entries()) {
        stateCount++;

        // Per-state metrics
        let stateMaxRegret = -Infinity;
        for (let i = 0; i < this.numActions; i++) {
          if (regrets[i] > stateMaxRegret) {
            stateMaxRegret = regrets[i];
          }
          totalRegret += Math.max(regrets[i], 0.0);
        }
        if (stateMaxRegret > maxRegret) maxRegret = stateMaxRegret;

        // Strategy entropy
        const avg = this.getAverageStrategy(stateKey);
        if (avg) {
          totalEntropy += computeEntropy(avg);
        }
      }

      const count = Math.max(stateCount, 1);
      const T = Math.max(this.iteration, 1);

      return {
        // Average positive regret per state, normalized by iterations.
        // Converges to 0 as T -> infinity (Blackwell's theorem).
        avgRegret: totalRegret / (count * T),
        // Maximum cumulative regret across all states and actions
        maxRegret: maxRegret === -Infinity ? 0 : maxRegret,
        // Average strategy entropy across states.
        // Higher = more mixed; lower = more deterministic.
        strategyEntropy: totalEntropy / count,
      };
    }

    /**
     * Deep copy for checkpointing.
     * @returns {RegretMatchingAgent}
     */
    clone() {
      const copy = new RegretMatchingAgent(this.numActions);
      copy.iteration = this.iteration;
      for (const [key, val] of this.cumulativeRegret.entries()) {
        copy.cumulativeRegret.set(key, new Float64Array(val));
      }
      for (const [key, val] of this.cumulativeStrategy.entries()) {
        copy.cumulativeStrategy.set(key, new Float64Array(val));
      }
      return copy;
    }
  }

  // ─────────────────────────────────────────────────────────────
  // Algorithm 3: Linear CFR (Regret Matching Plus, RM+)
  // ─────────────────────────────────────────────────────────────
  //
  // Two improvements over vanilla Regret Matching:
  //
  // 1. Regret clipping (the "+" in RM+):
  //    R^{T+1}_+(a) = max(R^T_+(a) + r^T(a), 0)
  //    Negative regrets are immediately clipped to zero.
  //    This prevents "regret debt" from slowing convergence.
  //    (Tammelin 2014)
  //
  // 2. Linear weighting of strategies:
  //    sigma_bar^T = sum_{t=1}^{T} t * sigma_t / sum_{t=1}^{T} t
  //    Later iterations are weighted more heavily in the average.
  //    This dramatically improves practical convergence speed.
  //    (Brown & Sandholm 2019, "Solving Imperfect-Information Games
  //     via Discounted Regret Minimization")
  //
  // Together these give O(1/T) convergence vs O(1/sqrt(T)) for vanilla RM.
  // This is what Libratus and Pluribus actually use.
  // ─────────────────────────────────────────────────────────────

  class LinearCFRAgent extends RegretMatchingAgent {
    constructor(numActions = 9) {
      super(numActions);
    }

    /**
     * RM+ update with linear strategy weighting.
     *
     * Differences from vanilla RM:
     * 1. After adding instantaneous regret, clip to zero:
     *    R_+(a) = max(R(a) + r(a), 0)  [vs R(a) = R(a) + r(a)]
     *
     * 2. Weight strategy accumulation by iteration number t:
     *    strategySum += t * currentStrategy  [vs strategySum += currentStrategy]
     *    This means sigma_bar = sum(t * sigma_t) / sum(t)
     *
     * @param {string} stateKey
     * @param {number} action
     * @param {Float64Array|Array<number>} actionValues
     * @param {Uint8Array|Array<number>} validMask
     * @param {number} [t] - current iteration (if omitted, uses this.iteration + 1)
     */
    updateRegrets(stateKey, action, actionValues, validMask, t) {
      this._ensureState(stateKey);

      const regrets = this.cumulativeRegret.get(stateKey);
      const strategySum = this.cumulativeStrategy.get(stateKey);

      // Value actually received
      const playedValue = actionValues[action];

      // Current strategy before update
      const currentStrategy = this.getStrategy(stateKey, validMask);

      // Iteration for linear weighting
      const iterWeight = (t !== undefined) ? t : (this.iteration + 1);

      // RM+ regret update: add instantaneous regret, then clip to zero
      for (let i = 0; i < this.numActions; i++) {
        if (validMask[i]) {
          const instantRegret = actionValues[i] - playedValue;
          regrets[i] = Math.max(regrets[i] + instantRegret, 0.0); // <-- the "+" clip
        } else {
          // Invalid actions should have zero regret
          regrets[i] = 0.0;
        }
      }

      // Linear weighting: multiply current strategy by iteration number.
      // This gives recent strategies more influence in the average,
      // dramatically improving convergence speed in practice.
      for (let i = 0; i < this.numActions; i++) {
        strategySum[i] += iterWeight * currentStrategy[i];
      }

      this.iteration++;
    }

    /**
     * Deep copy for checkpointing.
     * @returns {LinearCFRAgent}
     */
    clone() {
      const copy = new LinearCFRAgent(this.numActions);
      copy.iteration = this.iteration;
      for (const [key, val] of this.cumulativeRegret.entries()) {
        copy.cumulativeRegret.set(key, new Float64Array(val));
      }
      for (const [key, val] of this.cumulativeStrategy.entries()) {
        copy.cumulativeStrategy.set(key, new Float64Array(val));
      }
      return copy;
    }
  }

  // ─────────────────────────────────────────────────────────────
  // PPO-like Agent (Intentional Failure Mode)
  // ─────────────────────────────────────────────────────────────
  //
  // This agent uses a simple policy gradient (REINFORCE) to optimize
  // the LAST iterate of its policy. It does NOT maintain or use an
  // average strategy.
  //
  // WHY THIS FAILS:
  // In two-player zero-sum games, optimizing the last iterate causes
  // cycling behavior. Player 1 adapts to beat Player 2's current
  // strategy, then Player 2 adapts to beat Player 1's new strategy,
  // and so on — like rock-paper-scissors where each player keeps
  // switching. The strategies never settle down.
  //
  // The fix (used by RM and FP) is to deploy the AVERAGE strategy,
  // which smooths out the cycling and converges to Nash.
  //
  // This agent exists solely to demonstrate this failure mode in
  // the Grid War visualization.
  // ─────────────────────────────────────────────────────────────

  class PPOAgent {
    /**
     * @param {number} numActions
     */
    constructor(numActions = 9) {
      this.numActions = numActions;

      // Policy logits per state (parameterization, not probabilities)
      // Map<stateKey, Float64Array>
      this.policy = new Map();

      // Learning rate for REINFORCE updates
      this.learningRate = 0.01;
    }

    /**
     * Initialize policy logits to zero (uniform softmax) for a new state.
     * @param {string} stateKey
     */
    _ensureState(stateKey) {
      if (!this.policy.has(stateKey)) {
        // Zero logits -> uniform distribution via softmax
        this.policy.set(stateKey, new Float64Array(this.numActions));
      }
    }

    /**
     * Select an action by sampling from softmax(logits), masked by valid actions.
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {number}
     */
    selectAction(stateKey, validMask) {
      this._ensureState(stateKey);
      const logits = this.policy.get(stateKey);
      const probs = softmax(logits, validMask);
      return sampleFromDistribution(probs);
    }

    /**
     * REINFORCE policy gradient update.
     *
     * For action a with reward r:
     *   logits[a] += lr * r * (1 - pi(a))
     *   logits[b] -= lr * r * pi(b)  for b != a
     *
     * This is the score function estimator:
     *   nabla_theta log pi(a|s) * r
     *
     * For softmax policy: nabla log pi(a) = e_a - pi
     * So the update is: theta += lr * r * (e_a - pi)
     *
     * CRITICAL: This only updates toward maximizing reward for the
     * current policy. There is NO average strategy tracking.
     * This is exactly why it fails in adversarial settings.
     *
     * @param {string} stateKey
     * @param {number} action - action taken
     * @param {number} reward - reward received
     */
    update(stateKey, action, reward) {
      this._ensureState(stateKey);

      const logits = this.policy.get(stateKey);

      // Compute current probabilities (need full mask for gradient;
      // use all-ones since we update the full logit vector)
      const allValid = new Uint8Array(this.numActions).fill(1);
      const probs = softmax(logits, allValid);

      // REINFORCE gradient: theta += lr * reward * (indicator - pi)
      for (let i = 0; i < this.numActions; i++) {
        if (i === action) {
          logits[i] += this.learningRate * reward * (1.0 - probs[i]);
        } else {
          logits[i] -= this.learningRate * reward * probs[i];
        }
      }
    }

    /**
     * Returns the CURRENT policy (last iterate).
     *
     * THIS IS NOT AVERAGED. This is the whole problem.
     * In adversarial settings, this cycles and never converges.
     *
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @returns {Float64Array}
     */
    getLastIterateStrategy(stateKey, validMask) {
      this._ensureState(stateKey);
      const logits = this.policy.get(stateKey);
      return softmax(logits, validMask);
    }
  }

  // ─────────────────────────────────────────────────────────────
  // Best Response Agent (for exploitability computation)
  // ─────────────────────────────────────────────────────────────
  //
  // Given a function that returns the opponent's average strategy,
  // this agent always plays the action that maximizes expected utility.
  //
  // Exploitability of a strategy sigma is defined as:
  //   e(sigma) = max_{sigma'} u(sigma', sigma) - v*
  // where v* is the game value.
  //
  // In a Nash equilibrium, exploitability is zero: no deviation
  // can improve utility.
  //
  // Computing exploitability requires finding the best response,
  // which is what this agent does.
  // ─────────────────────────────────────────────────────────────

  class BestResponseAgent {
    /**
     * @param {Function} opponentAvgStrategyFn - function(stateKey) -> Float64Array
     *        Returns the opponent's average strategy for a state
     */
    constructor(opponentAvgStrategyFn) {
      this.getOpponentStrategy = opponentAvgStrategyFn;
    }

    /**
     * Play the action that maximizes expected utility against the
     * opponent's average strategy.
     *
     * argmax_a E_{sigma_{-i}} [u(a, sigma_{-i})]
     *
     * When actionValues are provided directly (pre-computed expected
     * utilities), simply picks the highest-valued valid action.
     *
     * @param {string} stateKey
     * @param {Uint8Array|Array<number>} validMask
     * @param {Float64Array|Array<number>} actionValues - expected utility per action
     * @returns {number}
     */
    selectAction(stateKey, validMask, actionValues) {
      let bestAction = -1;
      let bestValue = -Infinity;

      for (let i = 0; i < validMask.length; i++) {
        if (validMask[i] && actionValues[i] > bestValue) {
          bestValue = actionValues[i];
          bestAction = i;
        }
      }

      // Fallback: if no valid action found, pick first valid
      if (bestAction === -1) {
        for (let i = 0; i < validMask.length; i++) {
          if (validMask[i]) return i;
        }
      }

      return bestAction;
    }
  }

  // ─────────────────────────────────────────────────────────────
  // Deterministic Bots (for testing and demonstration)
  // ─────────────────────────────────────────────────────────────

  /**
   * AlwaysTopRightBot: deterministic, exploitable bot.
   * Always tries to move toward the top-right corner of the grid.
   * Used as a sanity check — any reasonable learning algorithm
   * should crush this bot.
   *
   * Movement priority: UP-RIGHT > RIGHT > UP > other valid moves.
   * Action encoding (3x3 grid directions):
   *   0=NW  1=N   2=NE
   *   3=W   4=Stay 5=E
   *   6=SW  7=S   8=SE
   *
   * So top-right preference: 2 (NE) > 5 (E) > 1 (N) > ...
   */
  class AlwaysTopRightBot {
    /**
     * @param {string} stateKey - (unused, deterministic policy)
     * @param {Uint8Array|Array<number>} validMask
     * @param {{row: number, col: number}} [playerPos] - current position (optional, for smarter routing)
     * @returns {number}
     */
    selectAction(stateKey, validMask, playerPos) {
      // Priority order: NE, E, N, NW, SE, Stay, W, S, SW
      const priority = [2, 5, 1, 0, 8, 4, 3, 7, 6];

      for (const action of priority) {
        if (action < validMask.length && validMask[action]) {
          return action;
        }
      }

      // Ultimate fallback
      for (let i = 0; i < validMask.length; i++) {
        if (validMask[i]) return i;
      }

      return 0;
    }
  }

  /**
   * RandomBot: uniform random over valid actions.
   * The baseline that all agents should beat.
   * Expected performance in a symmetric game: 50% win rate.
   */
  class RandomBot {
    /**
     * @param {string} stateKey - (unused)
     * @param {Uint8Array|Array<number>} validMask
     * @returns {number}
     */
    selectAction(stateKey, validMask) {
      return sampleFromDistribution(uniformDist(validMask));
    }
  }

  // ─────────────────────────────────────────────────────────────
  // Export to window.GridWar
  // ─────────────────────────────────────────────────────────────

  // Algorithms
  GW.FictitiousPlayAgent = FictitiousPlayAgent;
  GW.RegretMatchingAgent = RegretMatchingAgent;
  GW.LinearCFRAgent = LinearCFRAgent;
  GW.PPOAgent = PPOAgent;
  GW.BestResponseAgent = BestResponseAgent;

  // Bots
  GW.AlwaysTopRightBot = AlwaysTopRightBot;
  GW.RandomBot = RandomBot;

  // Utility functions (exposed for testing and external use)
  GW.uniformDist = uniformDist;
  GW.sampleFromDistribution = sampleFromDistribution;
  GW.computeEntropy = computeEntropy;
  GW.softmax = softmax;

})();
