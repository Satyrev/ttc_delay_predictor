# What drives delays

Effects on the odds of a delay of at least 10 minutes in a line-hour, from the logistic model's weights.

| group | feature | odds ratio | log-odds |
| --- | --- | ---: | ---: |
| line | Line 4 | 0.29 | -1.225 |
| line | Line 1 | 1.92 | +0.651 |
| line | Line 2 | 1.78 | +0.574 |
| weekday hour | 17:00 | 1.41 | +0.342 |
| weekday hour | 16:00 | 1.30 | +0.265 |
| weekday hour | 18:00 | 1.24 | +0.216 |
| weekday hour | 11:00 | 0.79 | -0.230 |
| weekday hour | 09:00 | 0.72 | -0.335 |
| weekday hour | 07:00 | 0.70 | -0.356 |
| weekday | Sun | 0.97 | -0.030 |
| weekday | Fri | 1.03 | +0.029 |
| weekday | Sat | 1.03 | +0.027 |
| month | Dec | 1.16 | +0.148 |
| month | Jul | 0.90 | -0.107 |
| month | Nov | 1.10 | +0.098 |
| recent history | Line 90-day rate | 1.39 | +0.332 |
| recent history | Line 30-day rate | 1.04 | +0.043 |
| recent history | Line-and-hour 90-day rate | 1.04 | +0.040 |
| calendar flags | First service hour | 1.72 | +0.540 |
| calendar flags | Holiday | 0.78 | -0.247 |
| calendar flags | Weekend | 0.88 | -0.125 |
| weather | Below freezing | 1.15 | +0.144 |
| weather | Freezing and wet | 1.06 | +0.063 |
| weather | Wet hour | 0.97 | -0.028 |

Line, weekday and month effects compare a category with the average of its group. For the rest, flags: on vs off; continuous: per standard deviation. The weekday hour rows are the combined effect on an ordinary (non-holiday) Tuesday: the hour's weight against the average hour, plus each calendar flag that is on at that hour. 1.00 is an average hour with no flag.

These are associations in a linear model, not causes. The 7-, 30- and 90-day history rates are correlated, so they share weight between them; read them as a group.
