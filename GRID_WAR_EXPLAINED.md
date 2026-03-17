# Grid War — Multi-Agent Self-Play Research Lab

## What Is This?

Grid War is a **research-grade implementation** of multi-agent reinforcement learning that demonstrates why standard AI (like PPO/ChatGPT-style training) **fails** in competitive games, and what actually works instead.

It's based on **Noam Brown's Multi-Agent AI lecture at UC Berkeley (2025)** — the same researcher behind Meta's Pluribus (the AI that beat world-champion poker players).

You're not just watching pretty animations. You're watching **mathematical convergence to Nash equilibrium** happen in real-time.

---

## The Problem This Solves

### Why Does Normal RL Fail?

Imagine training an AI to play Rock-Paper-Scissors using standard reinforcement learning (PPO):

1. AI learns to play Rock (because it beat Scissors last time)
2. Opponent switches to Paper
3. AI learns to play Scissors
4. Opponent switches to Rock
5. **Cycle repeats forever — never converges**

This is called the **non-stationarity problem**. When your opponent is also learning, the "right answer" keeps changing. PPO chases a moving target and never catches it.

### What Actually Works

The solution comes from **game theory** (1950s math, not deep learning):

> **Don't deploy your latest strategy. Deploy the AVERAGE of all strategies you've ever played.**

The latest strategy oscillates wildly. But the average smooths out and converges to a **Nash Equilibrium** — a strategy that NO opponent can exploit.

This is exactly what Grid War demonstrates visually.

---

## The Three Algorithms

### FP — Fictitious Play (Brown, 1951)

The oldest algorithm. Each player:
1. Tracks what the opponent has played on average
2. Plays the best response to that average
3. Repeats

**Convergence**: Slow — O(1/sqrt(T)). Takes ~1000+ generations.

**Think of it as**: "I'll assume you play your historical average, and I'll counter that."

---

### RM — Regret Matching (Hart & Mas-Colell, 2000)

Each player tracks **regret** — "how much do I wish I had played action X more?"

The update rule:
```
next_strategy[action] = max(cumulative_regret[action], 0) / total_positive_regret
```

Play actions **proportional to how much you regret not playing them**.

**Convergence**: O(1/sqrt(T)). Better than FP in practice.

**Think of it as**: "I regret not going right more often, so I'll go right more next time."

This is the foundation of all modern poker AI.

---

### Linear CFR — Counterfactual Regret Minimization Plus (Brown & Sandholm, 2019)

Two improvements over basic Regret Matching:

1. **RM+ (Regret Matching Plus)**: Clip negative regrets to zero immediately. Don't let "regret debt" slow you down.

2. **Linear weighting**: Recent iterations count more than old ones. Weight iteration t by t itself.

```
strategy_average = sum(t * strategy_t) / sum(t)
```

**Convergence**: O(1/T) — **10x faster** than vanilla RM.

**Think of it as**: RM but faster because it forgets old mistakes and focuses on recent lessons.

**This is what Libratus and Pluribus actually used to beat human poker champions.**

---

## The Game: Grid War

```
  0 1 2 3 4 5 6 7 8 9
0 B . . . . . . . . .      B = Blue Agent (Player 1)
1 . . . . . . . . . .      R = Red Agent (Player 2)
2 . . . . . . . . . .      # = Blue Wall
3 . . . . . . . . . .      % = Red Wall
4 . . . . . . . . . .      . = Empty
5 . . . . . . . . . .
6 . . . . . . . . . .
7 . . . . . . . . . .
8 . . . . . . . . . .
9 . . . . . . . . . R
```

**Rules:**
- 10x10 grid, two agents start at opposite corners
- Each turn, both players move **simultaneously** (neither knows the other's move)
- 9 possible actions: Move (UP/DOWN/LEFT/RIGHT), Place Wall (4 directions), Claim Territory
- **Walls** block movement and define territory boundaries
- **Claim** triggers flood-fill: if your walls fully enclose an empty region, you capture it
- After 100 turns, whoever controls more territory wins
- **Zero-sum**: your gain = opponent's loss

**Why this game is interesting for research:**
- Simultaneous moves create imperfect information (like poker)
- Territory control requires long-horizon planning
- Wall placement creates strategic depth (enclosure vs. blocking)
- Simple enough to train in a browser, complex enough to be non-trivial

---

## The Metrics Dashboard

### Exploitability (Most Important)

```
Exploitability = how much a perfect opponent can beat your strategy by
```

- **High** (e.g., 0.5): Your strategy has big holes. An expert can crush you.
- **Zero**: You've reached Nash Equilibrium. Nobody can do better than 50/50 against you.
- **Should decrease over training** — this is the primary proof that learning works.

### Average vs Last Iterate (The Key Insight)

Two lines on one chart:

- **Last Iterate** (red/dashed): The AI's current policy. Oscillates wildly like PPO in Rock-Paper-Scissors. Goes up, down, up, down — never settles.
- **Average Iterate** (blue/solid): The average of ALL policies over time. Converges smoothly to 50%.

**This is THE insight from Brown's lecture**: the average converges, the last iterate doesn't.

### Strategy Entropy

```
Entropy = how "random" the strategy is
```

- **0.0**: Completely deterministic (always plays the same move) — EXPLOITABLE
- **2.2** (max for 9 actions): Completely random — NOT optimal
- **~1.0-1.8**: Mixed strategy — the Nash equilibrium sweet spot

A mixed strategy means the AI intentionally randomizes. This is not a bug — **randomization is mathematically optimal** in competitive games. If you're predictable, you lose.

### Algorithm Race

Runs FP, RM, and Linear CFR simultaneously. Watch:
- **Linear CFR** (gold bar) reaches low exploitability first
- **RM** (green bar) follows
- **FP** (blue bar) is slowest

This visually proves Brown's slide 25: Linear CFR converges ~10x faster.

---

## File Structure

```
grid-war/
  index.html          Entry point — open in browser
  style.css           Dark research aesthetic
  game-engine.js      Core game: grid, rules, flood-fill territory, zero-sum rewards
  algorithms.js       FP, RM, Linear CFR, PPO (failure demo), utility bots
  self-play.js        Training loop, counterfactual values, metrics, algorithm race
  ui.js               Canvas renderer, Chart.js dashboard, UI controller
  human-vs-ai.js      Play against trained AI with transparency
  tests.js            7 automated tests validating Brown's lecture claims
```

### game-engine.js (729 lines)
The game itself. Key concepts:
- **State**: 10x10 grid with 5-channel encoding (empty, agent1, agent2, wall1, wall2)
- **Simultaneous moves**: Both intents computed, conflicts detected, non-conflicting applied
- **Flood-fill territory**: BFS from empty cells, checks if region is enclosed by one player
- **Perspective flip**: `getStateTensor(playerId)` swaps channels so one neural net can play both sides

### algorithms.js (959 lines)
All the game theory. Each algorithm implements:
- `selectAction(stateKey, validMask)` — pick a move
- `updateRegrets(stateKey, action, actionValues, validMask)` — learn from experience
- `getAverageStrategy(stateKey)` — the Nash-converging strategy
- `selectActionFromAverage(stateKey, validMask)` — deploy the equilibrium strategy

Also includes:
- **PPOAgent**: Intentionally broken — demonstrates WHY last-iterate fails
- **BestResponseAgent**: Always plays optimally against a fixed strategy (for measuring exploitability)
- **AlwaysTopRightBot / RandomBot**: Baselines for testing

### self-play.js (678 lines)
The training engine:
- **Counterfactual value computation**: "What would happen if I played each action?" This is what PPO lacks.
- **Regret updates**: Feed counterfactual values into RM/CFR for convergence
- **Probe games**: Separate evaluation games using last-iterate vs average-iterate to generate the comparison chart
- **AlgorithmRace**: Runs 3 trainers in parallel for head-to-head comparison

### ui.js (1552 lines)
The visual layer:
- **Canvas renderer**: Rounded cells, glow effects, territory overlay, action heatmaps
- **Chart.js integration**: 3 live-updating charts with dark theme
- **UIController**: Button bindings, keyboard shortcuts (Space=pause, Esc=stop), mode management

### human-vs-ai.js (711 lines)
Interactive play mode:
- Click adjacent cells to move, shift+click for walls, click yourself to claim
- Shows AI's policy heatmap (arrows with probability percentages)
- Post-game analysis: which of your moves were suboptimal vs what the AI would have played

### tests.js (880 lines)
7 tests, each proving a specific claim from Brown's lecture:

| # | Test | Brown Slide | What It Proves |
|---|------|-------------|----------------|
| 1 | Game Engine Integrity | — | Grid, actions, territory, cloning all work correctly |
| 2 | PPO Failure Mode | 18 | Last-iterate oscillates, never converges in zero-sum games |
| 3 | RM Convergence | 24 | Average strategy stabilizes, regrets are bounded |
| 4 | Exploitability Decrease | 9 | Training pushes strategy toward Nash equilibrium |
| 5 | Linear CFR vs RM Speed | 25 | CFR converges faster than vanilla RM |
| 6 | Deterministic Exploit | — | Trained AI crushes predictable opponents |
| 7 | Strategy Entropy | 9 | Equilibrium strategies are mixed (randomized), not pure |

---

## The Math Behind It

### Nash Equilibrium
A set of strategies where **no player can improve by changing only their own strategy**.

```
For all players i, for all alternative strategies s':
  utility(current_strategy_i, opponents) >= utility(s', opponents)
```

In a 2-player zero-sum game, this means: against a Nash player, you can never do better than breaking even.

### Exploitability
```
exploitability(strategy) = max_opponent utility(opponent, strategy) - game_value
```
At Nash equilibrium, exploitability = 0. Grid War measures this by pitting the average strategy against a greedy best-response opponent.

### Regret
```
regret(action_a) = value_if_I_played(a) - value_I_actually_got
```
Cumulative regret drives the learning. Positive regret means "I should play this more." The RM update rule is:
```
probability(action) = max(regret(action), 0) / sum(max(regret, 0))
```

### Convergence Theorem (Brown 2025, slide 14)
> In balanced 2-player zero-sum games, if both players use regret matching, the average strategies converge to Nash equilibrium at rate O(1/sqrt(T)).

Linear CFR improves this to O(1/T) through regret clipping and linear weighting.

---

## Why This Matters

This isn't just a toy. The exact same algorithms power:

- **Libratus** (2017): Beat top poker professionals in heads-up no-limit Texas Hold'em
- **Pluribus** (2019): Beat 6 poker professionals simultaneously in 6-player poker
- **Diplomacy AI** (2022): First AI to achieve human-level play in Diplomacy, a 7-player negotiation game

The insight — **average iterate converges, last iterate doesn't** — is one of the most important results in multi-agent AI. Standard RL (PPO, DQN, etc.) fails in competitive settings because it optimizes the last iterate. Game-theoretic algorithms succeed because they reason about what-ifs (counterfactuals) and deploy the average.

Grid War lets you **see** this happen in real-time, in your browser, with no ML background required.
