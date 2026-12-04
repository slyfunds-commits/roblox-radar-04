[![Roblox Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/slyfunds-commits/roblox-radar-04/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/slyfunds-commits/roblox-radar-04/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Roblox Radar: despiked trend + regime list

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) on make.fun.

`main.py` (Python 3.13, stdlib only) reads one snapshot, despikes each
game's daily visits (cap at 3x the median of its positive days), computes
21 trend/quality features, scores with two OLS models fitted on the 12
practice snapshots (`weights.json`), rank-averages them, and cuts the
list by the week kind read off the established games (empty in a
nothing-week, 2 quiet, 6 normal, 10 viral). Deterministic, ~0.1s a case.
