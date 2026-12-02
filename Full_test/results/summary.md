IQM over seeds with 95% bootstrap CI [low, high]. Every seed is evaluated on the same held-out roads. Time to exit only counts episodes that made the exit.

| Model | SimBa | Seeds | Made exit | Crashed | Time to exit (s) | Off road / spun out | Missed exit | Timed out | Avg reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ppo | off | 3 | 23.3% [22.0, 24.0] | 50.0% [46.0, 52.0] | 33.5 [32.1, 34.3] | 0.0% [0.0, 0.0] | 26.7% [24.0, 30.0] | 0.0% [0.0, 0.0] | -2.0 [-2.5, -1.4] |
| ppo | on | 3 | 24.0% [20.0, 30.0] | 50.7% [46.0, 58.0] | 32.3 [28.8, 34.3] | 0.0% [0.0, 0.0] | 25.3% [22.0, 32.0] | 0.0% [0.0, 0.0] | -2.2 [-4.0, -1.3] |
| ppo-plus | off | 3 | 0.0% [0.0, 0.0] | 32.0% [22.0, 42.0] | - | 0.0% [0.0, 0.0] | 68.0% [58.0, 78.0] | 0.0% [0.0, 0.0] | -1.4 [-3.3, 0.6] |
| ppo-plus | on | 3 | 0.0% [0.0, 0.0] | 34.7% [34.0, 36.0] | - | 0.0% [0.0, 0.0] | 65.3% [64.0, 66.0] | 0.0% [0.0, 0.0] | -1.3 [-1.6, -0.9] |
| q-lambda | off | 3 | 78.0% [76.0, 82.0] | 22.0% [18.0, 24.0] | 32.4 [32.0, 32.9] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 10.5 [9.7, 11.8] |
| q-lambda | on | 3 | 77.3% [72.0, 84.0] | 21.3% [12.0, 28.0] | 31.5 [31.3, 31.7] | 0.0% [0.0, 0.0] | 1.3% [0.0, 4.0] | 0.0% [0.0, 0.0] | 10.5 [8.9, 12.7] |

SimBa on minus off (IQM difference, 95% bootstrap CI). A CI that doesn't cross 0 is likely a real difference (only 3 seeds, so treat it as rough). Higher exit rate and lower crash rate / time to exit are better.

| Model | Made exit (points) | Crashed (points) | Time to exit (s) |
| --- | --- | --- | --- |
| ppo | +0.7 [-3.3, +6.0] | +0.7 [-5.3, +8.0] | -1.2 [-4.7, +1.4] |
| ppo-plus | +0.0 [+0.0, +0.0] | +2.7 [-6.7, +12.0] | - |
| q-lambda | -0.7 [-6.7, +5.3] | -0.7 [-8.0, +6.7] | -0.9 [-1.4, -0.5] |
