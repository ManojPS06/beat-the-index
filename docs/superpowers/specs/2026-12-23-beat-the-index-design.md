# beat-the-index: design

**Why:** resume project comparing algorithms of rising complexity under identical, realistic conditions.

**Goal:** replay 10 years of Nifty 50 daily data; each algorithm sees only the past; results in the terminal.

**Rules:** Rs 10,00,000 start; decide at close, trade next open; long-only target weights, rest cash;
0.1% cost per trade; first 252 days warm-up, not scored.

**Non-goals (now):** UI, real trading, price-target forecasting.

**Approaches considered:** A prediction ladder (chosen); B portfolio optimisation (later module);
C reinforcement learning (stretch, hard to defend).

**Stages:** 1) rules + online logistic + XGBoost. 2) LSTM, Transformer. Later: finance theory models.

**Known limit:** today's index members only (survivorship bias).
