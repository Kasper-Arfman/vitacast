**How this is computed.** The chosen network (see the [Models](/vitacast/model/) tab) runs in
your browser: nothing you enter is sent anywhere. It predicts the risk of dying in every year of
age from your birth year, sex and income. Birth year plus age gives the calendar year, so the
model can learn how mortality changes over time and between generations. Your curve starts at
the age you are in the year you picked. Without a sex we average women and men, weighted by how
many of each are in the data. Without an income we predict at the 10 income deciles of the
participants (from the poorest tenth to the richest) and average the curves. The network is the
dashed line (a model, not data).
