# 0004 Never export a correction the data cannot show helps

**Decision.** There are two guards. Before export, the gate keeps a correction only if it lowers the predicted
leakage in at least 95 % of joint draws (fit posterior × mixer bootstrap over holds). After the vehicle applies it,
`hydroid verify` runs the same short test before and after and says keep, revert or inconclusive. A withheld
correction is identity or zero, with a plain reason in the card.

**Why.** A confident-looking wrong correction is worse than none. G9 and G10 measure both guards.
