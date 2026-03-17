# Grid War — Multi-Agent Self-Play Research Lab

> A browser-based research testbed that demonstrates **self-play convergence**, **minimax equilibrium**, and **exploitability minimization** — the same game-theoretic foundations behind Meta's poker AI Libratus and Pluribus.

Based on **Noam Brown's Multi-Agent AI lecture (UC Berkeley, 2025)**.

![Status](https://img.shields.io/badge/status-research--grade-blue)
![Tests](https://img.shields.io/badge/tests-7%2F7%20passing-brightgreen)
![Zero Dependencies](https://img.shields.io/badge/deps-zero%20(CDN%20only)-orange)

---

## Why This Exists

Standard reinforcement learning (PPO, DQN, etc.) **fails** in competitive multi-agent settings.

When Agent A updates its policy, the environment from Agent B's perspective changes. Q-values become meaningless. The agents cycle endlessly — like two players forever switching between Rock, Paper, and Scissors — never converging.

**Grid War makes this failure visible**, then shows what actually works: game-theoretic algorithms whose **average strategy** provably converges to Nash Equilibrium.

---

## Live Demo

```bash
# No install. No build step. Just:
python3 -m http.server 8080

# Open http://localhost:8080
```

---

## What You'll See

```
+---------------------------+--------------------------------------+
|                           |  Algorithm: [FP] [RM] [Linear CFR]  |
|     10x10 GAME GRID       |  Generation: 1,247   Speed: 5       |
|                           +--------------------------------------+
|   Blue = You / Agent 1    |  EXPLOITABILITY             0.0000  |
|   Red  = AI  / Agent 2    |  [chart: converging to zero]        |
|                           |                                      |
|   Walls = Territory       |  AVG vs LAST ITERATE         50.0%  |
|   boundaries              |  [smooth blue vs chaotic red line]   |
|                           |                                      |
|                           |  STRATEGY ENTROPY             1.56  |
|                           |  [stabilizes at mixed strategy]      |
+---------------------------+--------------------------------------+
|  [ TRAIN ]  [ PAUSE ]  [ TESTS ]  [ PLAY AI ]  [ RACE ]        |
+------------------------------------------------------------------+
```

**The key chart**: AVG vs LAST ITERATE — the red line (last policy) oscillates wildly, while the blue line (average policy) converges smoothly to 50%. That's the entire lecture in one visual.

---

## The Game

Two agents on a 10x10 grid. Opposite corners. 100 turns. Simultaneous moves.

| Action | What It Does |
|--------|-------------|
| Move (UP/DOWN/LEFT/RIGHT) | Move your agent to an adjacent empty cell |
| Wall (4 directions) | Place a permanent wall next to you |
| Claim | Flood-fill: capture empty regions enclosed by your walls |

**Zero-sum**: your territory gain = opponent's territory loss.

**Simultaneous moves** are the key design choice — neither player knows what the other chose. This creates the same imperfect-information structure as poker, which is why standard RL fails and game-theoretic algorithms are required.

---

## Three Algorithms

| Algorithm | Origin | Convergence Rate | How It Works |
|-----------|--------|-----------------|--------------|
| **Fictitious Play (FP)** | Brown, 1951 | O(1/sqrt(T)) | Best-respond to opponent's historical average |
| **Regret Matching (RM)** | Hart & Mas-Colell, 2000 | O(1/sqrt(T)) | Play actions proportional to how much you regret not playing them |
| **Linear CFR (RM+)** | Brown & Sandholm, 2019 | O(1/T) | RM + clip negative regrets + weight recent iterations more |

Linear CFR is what **Libratus** and **Pluribus** actually used to beat world poker champions.

The critical insight shared by all three: **deploy the average strategy, not the latest one.**

### Why PPO Fails (included as a demo)

PPO optimizes the **last iterate** — whatever the current policy is. In adversarial settings, this causes cycling:

```
PPO Agent 1: "I'll go RIGHT (because LEFT lost last time)"
PPO Agent 2: "I'll block RIGHT (because they went RIGHT)"
PPO Agent 1: "I'll go LEFT (because RIGHT got blocked)"
PPO Agent 2: "I'll block LEFT..."
... forever, never converging
```

Grid War includes a PPO agent specifically to demonstrate this failure mode. Test #2 validates it.

---

## Metrics Dashboard

| Metric | What It Measures | At Convergence |
|--------|-----------------|----------------|
| **Exploitability** | How much a perfect opponent could beat your strategy | Approaches 0 |
| **Avg vs Last Iterate** | Average policy win rate vs current policy win rate | Average: stable 50%. Last: oscillating |
| **Strategy Entropy** | How mixed/random the strategy is | Medium (~1.5 bits) — intentional randomization |

**Exploitability = 0** means Nash Equilibrium: no opponent in the universe can do better than 50/50 against you.

**Positive entropy** means the AI learned that **being unpredictable is optimal**. A deterministic strategy can always be exploited.

---

## Automated Test Suite

7 tests validating specific claims from Brown's lecture. All pass.

| # | Test | Validates | Result |
|---|------|-----------|--------|
| 1 | Game Engine Integrity | Grid, actions, territory, zero-sum | PASS |
| 2 | PPO Failure Mode | Last-iterate oscillates (slide 18) | PASS |
| 3 | RM Convergence | Average strategy stabilizes (slide 24) | PASS |
| 4 | Exploitability Decrease | Approaches Nash equilibrium (slide 9) | PASS |
| 5 | Linear CFR vs RM Speed | CFR converges faster (slide 25) | PASS |
| 6 | Deterministic Exploit | Trained AI beats predictable bots | PASS |
| 7 | Strategy Entropy | Equilibrium is mixed, not pure (slide 9) | PASS |

Run them in-browser (click TESTS) or via Node:

```bash
node -e "
  global.window = {};
  global.document = { addEventListener: function(){} };
  global.performance = { now: () => Date.now() };
  require('./game-engine.js');
  require('./algorithms.js');
  require('./self-play.js');
  require('./tests.js');
  window.GridWar.runTests(r => {
    if (r.status !== 'running')
      console.log(r.status === 'pass' ? 'PASS' : 'FAIL', r.name, '-', r.message);
  });
"
```

---

## Human vs AI Mode

Play against the trained AI with full transparency:

- **Click** adjacent cells to move
- **Shift + click** to place walls
- **Click yourself** to claim territory
- AI shows **policy heatmap** (arrows with probability %) after each move
- **Post-game analysis** tells you which moves were suboptimal

---

## Project Structure

```
grid-war/
  index.html           Entry point (open in browser, no build step)
  style.css            Dark research aesthetic
  game-engine.js       10x10 grid, simultaneous moves, flood-fill territory
  algorithms.js        FP, RM, Linear CFR, PPO (failure demo), bots
  self-play.js         Training loop, counterfactual values, metrics
  ui.js                Canvas renderer, Chart.js dashboard, controls
  human-vs-ai.js       Interactive play with AI transparency
  tests.js             7 automated validation tests
```

**Zero build tools. Zero npm packages. One HTML file, one CDN (Chart.js).**

---

## The Math

**Nash Equilibrium**: A strategy profile where no player can improve by unilaterally deviating.

```
For all i, for all sigma'_i:
  u_i(sigma*_i, sigma*_{-i}) >= u_i(sigma'_i, sigma*_{-i})
```

**Exploitability**: Distance from Nash.

```
e(sigma) = max_{sigma'} u_{-i}(sigma', sigma) - v*
```

Where v* is the game value. At Nash, e = 0.

**Regret Matching Update**:

```
cumulative_regret[a] += value_of(a) - value_of(action_played)
strategy[a] = max(cumulative_regret[a], 0) / sum(max(cumulative_regret, 0))
```

**Convergence Theorem** (Brown 2025, slide 14): In 2-player zero-sum games, if both players use regret matching, their average strategies converge to Nash at rate O(1/sqrt(T)). Linear CFR achieves O(1/T).

---

## Real-World Impact

These exact algorithms power:

| System | Year | Achievement |
|--------|------|-------------|
| **Libratus** | 2017 | Beat top professionals in heads-up no-limit poker |
| **Pluribus** | 2019 | Beat 6 professionals simultaneously in 6-player poker |
| **CICERO** | 2022 | Human-level play in Diplomacy (7-player negotiation) |

Grid War demonstrates the same core principles in a visual, interactive, browser-based format.

---

## References

- Brown, N. (2025). *Multi-Agent AI*. UC Berkeley CS 294 Lecture.
- Brown, N. & Sandholm, T. (2019). *Solving Imperfect-Information Games via Discounted Regret Minimization*. AAAI.
- Hart, S. & Mas-Colell, A. (2000). *A Simple Adaptive Procedure Leading to Correlated Equilibrium*. Econometrica.
- Tammelin, O. (2014). *Solving Large Imperfect Information Games Using CFR+*. arXiv:1407.5042.
- Brown, G.W. (1951). *Iterative Solution of Games by Fictitious Play*. Activity Analysis of Production and Allocation.

---

## License

MIT

---

*Built as a living proof of Brown's 2025 lecture slides 9-29. Every chart maps to a theorem. Every test validates a claim. Built like it's going in the lecture itself.*
