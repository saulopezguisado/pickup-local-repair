# Dynamic Local Recovery for Spatiotemporal Group Formation under Minimum-Roster Constraints

Saul Lopez Guisado

Senior Project, Lawrence Technological University

Instructor: Dr. Bukaita

December 2026

## Abstract

A pickup game needs a minimum number of players, and one late cancellation can sink it. We model players who may hold several non-overlapping games, with minimum rosters and eligibility by distance and availability, and we propose local repair (LR), which changes only the games that a cancellation or arrival affects. For arbitrary explicit eligibility graphs, deciding whether a given number of games can be formed is NP-hard (by a standard reduction), and two cases remain open. We compare LR with four baselines without repair, three recovery competitors and the same repair from a second static start (SG), on synthetic data and with success rules fixed before the runs. At a cancellation probability of 0.30, LR's mean per-seed recovery rate (the average share of lost games formed at kickoff) was 0.477, against 0.196 to 0.254 for the baselines. SG, a greedy lower-quota repair (LQ-Greedy) and a rolling-horizon reoptimization (Rolling) had higher rates than LR and moved more already-assigned players, and SG was also faster. LR produced no constraint violation in any run. Of the compared methods that repair, it moved the fewest already-assigned players per restored game, and it ran faster than the three competitors. The comparison with a global CP-SAT reoptimization is not established. In exploratory robustness runs, LR's advantage over the baselines held in most settings where it could be assessed, but not under peak-hour arrivals. All results come from simulation.

Keywords: group formation; minimum roster; lower quotas; dynamic matching; cancellation recovery; local repair; spatiotemporal assignment.

## 1. Introduction

Pickup games depend on a minimum number of players. An organizer posts a game, players join, and the game is played only if it reaches its minimum roster. Two features make this hard to coordinate. A player can join only games that are close enough and that fall inside the player's free time. And players cancel after committing, so a game that was viable can drop below its minimum. When that happens, the remaining players lose the game unless someone else takes the open place.

A recovery method has to decide who fills that place. Moving a player from another game can save the affected game, but it disrupts a player who had planned around a different one. A global reoptimization can save more games while reshuffling many commitments. We study this trade-off and ask three research questions.

RQ1. After a cancellation, how often does local repair restore games that fell below their minimum (a lost game counts as restored when its game is formed at its kickoff, Section 7), compared with no repair and with other recovery methods?

RQ2. What does each recovery method cost, in already-assigned players moved and in runtime?

RQ3. Which static assignment gives the starting point, and how close is it to an exact solution?

We propose local repair (LR), which responds to each cancellation and arrival by changing only the games the event affects. We define assignment disruption (algorithmic churn) as the number of already-assigned players, other than the cancelling player, whose set of games changes in an event. It counts moves made by the algorithm and does not measure how players feel about a move or what a move costs them. At a cancellation probability of 0.30, LR restores a clearly higher share of lost games than four baselines without a repair step. We also compare it with a greedy lower-quota repair over the whole assignment (LQ-Greedy), a global reoptimization with the CP-SAT solver of Google OR-Tools (Global-CP), a rolling-horizon reoptimization (Rolling), and the same repair started from a second static assignment (SG). LQ-Greedy, Rolling and SG restore a higher share of lost games than LR and move more already-assigned players, and SG is also faster. Of the compared methods that repair, LR moves the fewest already-assigned players per restored game, and it runs faster than the three competitors (Sections 7.1, 7.3 and 7.4). The comparison with Global-CP is not established (Section 7.2). For the static start, a greedy heuristic with a repair step forms the most games of the heuristics we tested and matches the exact solver's number of games on most seeds, but not on all (Sections 6 and 8). In exploratory runs that change one factor at a time, LR's advantage over the baselines held in most settings where it could be assessed, but not under peak-hour arrivals (Section 7.7).

The paper makes four contributions. First, it formalizes group formation with a minimum roster per game and local recovery after late cancellations, and it applies a standard hardness reduction to the model, under stated assumptions and with two open cases (Section 3.5). Among the sources we reviewed, none combines online arrivals, lower quotas, eligibility limited by distance and time, and repair of games after cancellations (Section 2.6). Second, it gives a feasibility-preserving local repair procedure with five properties that hold on every event stream (Section 4.5). Third, it compares that procedure with simple baselines and with three recovery competitors on new seeds, with the same event stream for every method, success rules fixed before the runs and paired statistical tests, and it repeats the comparison in 21 one-factor settings. Fourth, it measures the trade-off between restored games and disrupted players and shows that local repair occupies its low-disruption end.

## 2. Related work

We group the prior work by the four questions our model combines: which participants may join a group, whether a group needs a minimum size, how arrivals are handled, and how an assignment is repaired after it changes.

### 2.1 Assignment under spatial, temporal and capacity limits

Huang et al. (2026) and Zhou et al. (2022) study bilateral-preference task assignment in spatial crowdsourcing. In both papers each task goes to at most one worker, and each worker has a capacity limit. Huang et al. study the dynamic case, where tasks and workers arrive in real time, and they state that their problem is NP-hard (Theorem 1, p. 1617). Zhou et al. study the offline case: one batch over fixed sets of tasks and workers (p. 1689). Zhou et al. state NP-hardness with a reduction from k-set packing (Theorem 1, p. 1690). The reduction asserts that each worker's satisfaction equals the weight of its set. It does not construct preference values that produce arbitrary weights, and it does not address stability. We do not cite Zhou et al. for NP-hardness.

She et al. (2015) and She et al. (2016) study event-participant planning. In She et al. (2015), each user may attend several events, and attending several events creates spatiotemporal conflicts and travel costs (p. 1629). She et al. (2016) add conflict constraints to a matching formulation and give an online variant. Neither paper forms groups as units. Their event capacities are upper bounds only. She et al. (2015) combine spatial, temporal and capacity limits in one model. She et al. (2016) take conflicting event pairs as an input set, and describe timetable and location overlaps only as examples (p. 2282). Our model does not claim that combination as new.

### 2.2 Minimum participants and the closest prior work

Cheng et al. (2021) is the closest prior work we read in full. It studies Global Event Planning with Constraints (GEPC). Each event has a participation lower bound and an upper bound, each user has a travel budget, and a user's events must not conflict in time (p. 476). Its incremental variant, Incremental Event Planning, adapts an existing plan after changes to a user's utility scores or travel budget, or to an event's times, location or participation bounds (p. 475). One of its algorithms (Algorithm 4, pp. 478-479) handles a rise in an event's lower bound by moving surplus users from events that have more attendees than their own lower bound, and it stops moving users from an event once the event reaches that bound. The authors state that GEPC and the incremental problem are NP-hard. The text cites their earlier conference paper for this (pp. 475-476), and the conclusion says the paper proves it (p. 487). We report the statement as theirs and do not rely on it.

Li et al. (2014) study social event organization, in which each event has a minimum and a maximum number of attendees. Any event with at least one attendee must meet both bounds (p. 1208). The problem is NP-hard, by reduction from the Seminar Assignment Problem, and hard to approximate (p. 1209). Each user is assigned to at most one event (p. 1208). Time and location enter only through each user's innate affinity for an event, and scheduling of events is not studied (pp. 1207-1208). The paper has no time-overlap rule and no cancellations.

Arulselvan et al. (2018) study many-to-one matching with lower and upper quotas. It is the journal version of the same study that Arulselvan et al. (2015) presented at a conference (p. 185), and we read the journal version in full. Each post is either closed or holds a number of applicants between its lower and upper quota, each applicant is assigned to at most one post, and the goal is a maximum-weight assignment (pp. 187-189). The problem is NP-hard when each applicant has at most two acceptable posts and each post at most three, and this case, which they denote mlq(2,3), is APX-complete (Theorem 1, p. 190). Two cases are polynomial: every post has at most two acceptable applicants (Theorem 2, p. 190), and every upper quota is at most 2 (Theorem 3, p. 191). A greedy algorithm has an approximation guarantee of min{|P|, |A|, umax + 1}, where |P| is the number of posts, |A| the number of applicants and umax the largest upper quota. It can be implemented to run in O(|E| log |E|) time (Theorem 7, p. 200). Their model is offline. We do not cite it for arrivals, cancellations, a kickoff freeze, or applicants who hold several non-overlapping assignments.

Biró et al. (2010) study college admissions with lower quotas. We read the author version, so we cite sections. A college that does not reach its lower quota is closed, each applicant gets at most one college, and both sides have preference lists (their Section 2.1). A stable matching may not exist, and deciding whether one does is NP-complete even if no upper quota exceeds 3 (Theorem 1). The model is offline, with no arrivals or cancellations.

Our minimum roster is a lower quota on games. Our players have no preference lists, may hold several non-overlapping games, and face arrivals and cancellations.

### 2.3 Online arrivals

Fu et al. (2023) assign workers to tasks period by period. In each period a maximum-flow model matches workers to tasks, and the edge weights come from the Q values of a deep reinforcement learning model (DDQN) trained offline on historical data. Its stated objective is the number of tasks completed in each period (p. 4). We found no minimum number of workers per task in its model, and no cancellation step in its text. Huang et al. (2026) handle real-time arrivals in batches. She et al. (2016) study an online variant of event arrangement in which the arrangement for each arriving user is decided before the next user appears and cannot be revoked (p. 2283). Zhou et al. (2022) is offline and names online handling as future work (p. 1698).

Wu (2022) studies dynamic matching with teams in online video games. In each period one player arrives, and the matchmaker decides whether to form a session of two teams of n players from the players who are waiting (p. 619). Each player is of high or low skill. A session with a different number of high-skill players in the two teams costs a fairness penalty, and every player pays a waiting cost of one per period. The matchmaker minimizes the expected long-run cost per period (p. 619). Players have no locations or availability windows, and the model has no cancellations and no repair. A session needs exactly 2n players, and the players leave the pool when it forms (p. 619). The paper does not study pickup sports, and its fairness measure is skill balance.

Further sources study online arrivals and departures in other settings. Bernstein et al. (2019) study online bipartite matching with replacements. We read the arXiv version, so we cite sections and theorems. Clients arrive one at a time with all their edges, and the algorithm keeps a maximum matching while changing few earlier matches (abstract). The shortest-augmenting-path rule makes O(log^2 n) replacements per arrival on average (Theorem 1), and the same bound holds when servers have capacities (Theorem 3 and its section on capacitated assignment). Capacities are upper limits, and the model has only arrivals.

Anagnostopoulos et al. (2012) study online team formation. Tasks arrive over time, and each task needs a set of skills. For each task, a team that covers the skills is formed with small communication cost and a balanced workload (p. 839). The authors note that the problems are NP-hard (p. 839) . We found no minimum team size and no repair of a formed team.

Three of these sources study matching when agents leave on their own. Li et al. (2023) study fully online matching, in which all agents arrive online and leave after a sojourn time (p. 12014). Arrivals follow a known distribution, and sojourn times follow distributions with known expectations only (abstract). Each match is an irrevocable pair (p. 12015).

Aouad and Sarıtaç (2022) study agents who arrive by a Poisson process and abandon after an exponential sojourn time. We read the working paper version, so we cite sections and theorems. The platform pairs compatible agents on an edge-weighted graph (their Section 2). Akbarpour et al. (2020) study agents who arrive and depart at random, with each pair compatible at random (their Section 1). We read the working paper version of December 2018. If the planner can see who is about to depart, waiting beats matching at once (Theorem 1). If not, matching at once is close to optimal (abstract).

In these three models every match is a pair, and there are no locations, kickoff times or repair of a made match. LR uses no model of the cancellation process.

Among the sources we reviewed on online arrivals, we did not find one that has a per-game minimum roster and repairs a game that falls below it when a player arrives or cancels. Cheng et al. (2021) has a lower bound and a repair step, but it has no arriving players (Section 2.5).

### 2.4 Coalition formation

Zhao et al. (2024) study coalition-based task assignment, in which a spatial task may need several workers who share its reward. Coalitions are formed greedily and by a best-response equilibrium, and rewards are divided by each worker's marginal contribution. Priority goes to workers who arrive first at the platform. The task definition has a required workload, a deadline and a maximum reward (Definition 1, pp. 165-166). We found no minimum coalition size in the definitions or rules we read. A coalition therefore has no roster floor, and its reward depends on finishing in time.

### 2.5 Repair after an assignment changes

Cheng et al. (2021) is the one source here that updates an assignment incrementally under lower bounds. When an event's lower bound rises, its Algorithm 4 transfers surplus users from events that have more attendees than their own lower bound, and it stops transferring from an event once it reaches that bound (pp. 478-479). It also handles a user whose utility for an event falls to zero, for example when availability changes, and runs Algorithm 4 if the event drops below its lower bound (pp. 475, 481). It counts negative impact as the events that users can no longer attend (p. 476). Bernstein et al. (2019) allow earlier matches to change when a vertex arrives, which is recourse in online matching. They count the replacements per arrival (Theorem 1), as we count the players whose games change. The other sources do not repair an existing assignment after a change. Huang et al. (2026) can replace a task inside a batch before the batch result is final. She et al. (2016) states that its online decisions cannot be revoked (p. 2283). Our repair runs after each cancellation. It changes the affected game and, when it needs a player, a donor game. A donor must still be at or above its minimum roster after giving up that player.

Ramjattan et al. (2022) study dynamic group formation in an online social network, for groups such as study groups and gaming teams. The system recommends groups to users, and the host of a group decides whom to accept (p. 3). Four events trigger a corrective rule: a new user, a new group, a removed user and a closed group. After each rule, a greedy swap search exchanges users between groups when the swap lowers the total preference difference, and it looks only at nearby groups to limit the work (pp. 3-5). The objective, which they call system entropy, adds the variance of the number of users shown per group capacity to the mean preference difference (p. 3). Their groups have a capacity but no minimum size and no game time. The method works on recommendations, and a closed group only frees recommendation slots (p. 3).

Ropke and Pisinger (2006) propose an adaptive large neighborhood search for pickup and delivery with time windows. We read the author version, so we cite sections. Starting from a solution, it repeatedly removes requests and reinserts them with insertion heuristics, and one step can rearrange 30 to 40 percent of the requests (their Section 2). The problem is static, and vehicle capacities are upper limits. LR also fills the place a player leaves, but it acts once per event, only in the affected games, with no search loop. We do not claim that LR is an instance of this method.

### 2.6 Where this work sits

Cheng et al. (2021) already combine per-event minimum participants, time conflicts and incremental re-planning, so we do not claim that combination as new. What we add is the setting and a set of rules. The setting is recreational pickup games. The rules that differ from the model in Cheng et al. are the per-game radius and kickoff-time eligibility, the freeze of a game at kickoff, and event-driven repair of a continuing stream of player arrivals and cancellations. Cheng et al. do handle a user who withdraws (pp. 475, 481). We did not find player arrivals, a stream of events (their experiments apply one change or one batch of changes, p. 483) or a kickoff freeze, and the paper uses a travel budget rather than a per-game radius. We do not claim the donor rule as new. Its condition, that the donor stays above its lower bound, is the one in Cheng et al.'s Algorithm 4. Ramjattan et al. (2022) also correct a changing assignment locally after each event, so we do not claim event-driven local correction in itself as new. We also compare against an exact solver on the same feasible sets, and against three recovery competitors that we implemented for this model (Section 4.8). They are not published methods of any cited author.

Wu (2022) combines online arrivals with a required team size, so we do not say that arrivals with a required group size are new. Based on the literature reviewed, we did not identify a source that combines online arrivals, lower quotas, eligibility limited by distance and time, and repair of games after cancellations. Based on the literature reviewed, we did not identify a source on dynamic matching of recreational pickup-sports players to games. The closest in setting is Wu (2022), which matches video game players into team sessions. It differs in four ways: it has no locations or availability windows, no cancellations or repair, one session per player, and a skill-fairness objective (Section 2.3).

Table 1 compares the closest sources with LR, using what each source's text states. "No" means the model lacks the feature, and "pairs only" means every match has two agents.

Table 1. Closest related work compared with local repair (LR).

| Source | Setting | Minimum group size or lower quota | Repairs an existing assignment after a change | Location or time eligibility | Departures or cancellations |
|---|---|---|---|---|---|
| Cheng et al. (2021) | offline, then incremental | yes, event lower bound | yes, Algorithm 4 | yes, budget, time conflicts | yes, user withdraws |
| Arulselvan et al. (2018) | offline | yes, lower quota | no | no | no |
| Biró et al. (2010) | offline | yes, lower quota | no | no | no |
| Bernstein et al. (2019) | online, arrivals only | no, upper capacity only | yes, replacements | no | no |
| Li et al. (2023) | online | no, pairs only | no, irrevocable | no | yes, sojourn times |
| Aouad and Sarıtaç (2022) | online | no, pairs only | no | no | yes, abandonment |
| Akbarpour et al. (2020) | online | no, pairs only | no | no | yes, agents depart |
| Wu (2022) | online | yes, fixed team size | no | no | no |
| Ramjattan et al. (2022) | online | no, capacity only | yes, local swaps | no, distance as cost | yes, removed user |
| Ropke and Pisinger (2006) | offline | no, capacity only | no, search step | yes, time windows | no |
| This paper (LR) | online | yes | yes, local repair | yes, radius, kickoff time | yes, cancellations |

This review is not systematic. The sources here are the ones we read or checked. We did not search the online bipartite matching, dynamic resource allocation or the lower-bounded generalized assignment literatures exhaustively, and related pickup-game work may exist that we did not find.

### 2.7 Team formation and dynamic ride-sharing

Two further areas resemble the model. Lappas et al. (2009) study team formation, which selects a group of experts that covers a task's skill requirements at low communication cost. Its constraint is skill coverage: each required skill must be held by at least one member. A graded variant adds a minimum competence level per skill, but the paper studies the basic version (p. 470). A minimum team size appears as an objective on its own (p. 469) and at one end of a combined objective (p. 470). The problem definition does not impose one as a constraint. Ma et al. (2013) study dynamic ride-sharing, which serves real-time taxi requests by inserting each trip into the schedule of the taxi that adds the least travel distance. Its constraints are seat capacity and time windows, and its problem definition does not set a minimum number of riders. Neither paper repairs a group that falls below its minimum after a change.

### 2.8 Envy-free lower quotas and sports scheduling

Two further sources are related but supply no mechanism for our methods. Yokoi (2017) studies the Hospitals/Residents problem with lower quotas, which can have instances with no stable matching. The paper gives an algorithm that decides whether an envy-free matching exists for such an instance. With lower and upper quotas on subsets of doctors, deciding whether an envy-free matching exists is NP-hard in general and polynomial when the quotas are paramodular. The model is offline and has preference lists. Ortega (2016) is an arXiv preprint (we read version 1). It says it is forthcoming in Mathematics Today, and we found no published version. It examines an earlier algorithm that assigns tennis doubles games among friends. Given each player's availability by weekday, that algorithm maximizes the number of games, with exactly four players per game and at most one game per player per day (Section 1 of the preprint). Ortega shows that it can treat a flexible player unfairly, and that for any number of players per game some instances have no assignment that is both efficient and strongly envy-free (Theorem 1). The setting is a static weekly schedule with no location, arrivals, cancellations or recovery.

## 3. Model

### 3.1 Players, games and eligibility

A player $i$ has a location $(\varphi_i, \lambda_i)$ and an availability window $[a_i, b_i]$. A game $j$ has a location $(\varphi_j, \lambda_j)$, a start time $s_j$, an end time $e_j$, a minimum roster $L_j$ and a maximum roster $U_j$. Distance is the great-circle (Haversine) distance in miles, with mean Earth radius $R = 3958.76$ miles:

$$d(i,j)=2R\arcsin\sqrt{\sin^2\Bigl(\frac{\varphi_j-\varphi_i}{2}\Bigr)+\cos\varphi_i\,\cos\varphi_j\,\sin^2\Bigl(\frac{\lambda_j-\lambda_i}{2}\Bigr)}$$

Here $\varphi$ and $\lambda$ are latitude and longitude in radians, with subscript $i$ for the player and $j$ for the game. Player $i$ is eligible for game $j$ only when the distance $d(i,j)$ is at most the search radius $r$ and the temporal compatibility $T(i,j)$ is at least a threshold $\tau$. The compatibility is the share of the game's length that falls inside the player's window:

$$T(i,j)=\max\Bigl(0,\ \frac{\min(b_i,e_j)-\max(a_i,s_j)}{e_j-s_j}\Bigr)$$

The set of eligible pairs is the eligibility graph, and each eligible pair is an eligible edge.

Each eligible edge has an edge cost:

$$c(i,j)=\alpha\,\frac{d(i,j)}{r}+(1-\alpha)\bigl(1-T(i,j)\bigr)$$

The weight $\alpha$ is in $[0,1]$. A lower cost means a closer and better-timed match. Within the graph, $c$ lies between 0 and 1.

The threshold $\tau$ sets how much of a game a player must be free for. With $\tau = 0.5$, a player is eligible for a game when free for at least half of its length. Once assigned, such a player counts as one player toward the minimum roster $L_j$ and the maximum roster $U_j$ for the whole game, whatever the overlap fraction, and the model does not track attendance for part of a game. Partial overlap affects the assignment in one way only: it raises the edge cost through the term $1-T(i,j)$, so a player with a smaller overlap ranks lower among candidates. This is a modeling assumption (Section 10). We use $\tau = 0.5$ as a design choice. It is the most permissive of the three values we test, and it lets a player who can attend only part of a game count toward its roster. It has no empirical support and is not derived from player data. With $\tau = 1$ no partial attendance is allowed. The final runs use only $\tau = 0.5$. The robustness runs repeat the recovery comparison at $\tau = 0.75$ and $\tau = 1$ (Sections 5.6 and 7.7). There every method has a lower mean per-seed recovery rate, LQ-Greedy keeps the highest, and LR stays above each baseline, although the repair comparison is reliable only on extra seeds.

### 3.2 The overlap rule

Two games $j$ and $k$ overlap when $\max(s_j,s_k)<\min(e_j,e_k)$. Games that only touch at an endpoint do not overlap. A player may join several games, as long as no two of them overlap. This is the primary rule of the model. The one-game rule, in which each player holds at most one game, is the special case of Section 3.5. Under the overlap rule, a player with a 5 to 6 pm game may also join a 6 to 7 pm game, but not one from 5:30 to 6:30 pm. Back-to-back games at different fields are allowed. The model does not check whether the player can travel from the first field to the second in time, so the 6 to 7 pm game may be across the city (Section 10).

### 3.3 Formed games and the objective

A game is formed when at least $L_{j}$ players are assigned to it. A game with fewer players does not run, so its players produce no game. A game with more than $U_{j}$ players is over capacity, and its players are dropped from the final assignment.

The objective has two levels, ranked in strict order. The first level is the number of formed games. The second level is the total assignment quality $Q$, the sum below over the final assignment $M$:

$$Q=\sum_{(i,j)\in M}\bigl(1-c(i,j)\bigr)$$

A solution with one more formed game always beats a solution with a higher quality total. In the dynamic repair, the churn-penalty weight $\gamma \ge 0$ enters the candidate score of Section 4.4. It charges $\gamma$ for each change to the assignment that a candidate would make. A candidate who joins a game and leaves no other game (case (a)) costs $\gamma$, and a candidate who also moves out of a donor game (case (b)) costs $2\gamma$. The static objective in Section 3.4 has no $\gamma$.

All final runs use $\gamma = 0$, so the candidate score reduces to edge quality. The scores of Section 4.4 show what $\gamma$ can do: it subtracts $\gamma$ from every case (a) score and $2\gamma$ from every case (b) score. Candidates of one kind all lose the same amount, so $\gamma$ can change a choice only when a case (a) candidate and a case (b) candidate compete for the same place, and then it can only move the case (a) candidate ahead. It does not change which players are candidates.

A bound shows how large $\gamma$ needs to be. Because $c$ lies between 0 and 1, a case (a) score is at least $-\gamma$ and a case (b) score is at most $1-2\gamma$. For $\gamma \ge 1$ every case (a) candidate therefore scores at least as high as every case (b) candidate, and larger values cannot change that order. With $\alpha = 0.5$ and $\tau = 0.5$, an eligible edge costs at most 0.75, and the same holds from $\gamma = 0.5$. We run with $\gamma = 0$, so that the score is edge quality alone. A positive value can only move case (a) candidates ahead of donor moves, and the runs below found no choice that this changed.

An earlier sweep of $\gamma = 0$, $0.5$, $1$ and $2$ on 30 seeds at a cancellation probability of 0.10, not part of the final runs, changed no output value on any seed (120 rows, all non-timing columns identical across the four values for each seed). Only 18 events in the 30 seeds had a case (b) candidate, so that test was weak. The robustness runs (Section 5.6) repeat it on 200 seeds for LR and SG at $\gamma = 0.5$, $1$ and $2$. No repair choice changed: every choice was also the first candidate when rescored at $\gamma = 0$, and recovery, churn and the formation rate at time zero equal their $\gamma = 0$ values on every seed (Section 7.7). The result covers these values in this generator and does not show that $\gamma$ can never matter. The low disruption of LR does not come from the churn-penalty weight, which is zero in every final run and changed no choice where it was positive.

### 3.4 Exact formulation

The exact model has a binary variable $x_{ij}$ for each eligible edge and a binary variable $y_j$ for each game. Each assigned edge requires its game to exist:

$$x_{ij}\le y_j$$

The capacity of a game is at most $U_j$ when it exists:

$$\sum_{i} x_{ij}\le U_j\,y_j$$

A formed game has at least $L_j$ players:

$$\sum_{i} x_{ij}\ge L_j\,y_j$$

A player may not hold two overlapping games. For every player $i$ and every overlapping pair of games $j$ and $k$ that both are eligible for $i$:

$$x_{ij}+x_{ik}\le 1$$

The model maximizes the two-level objective in the order given above:

$$\operatorname{lexmax}\Bigl(\sum_{j} y_j,\ \sum_{(i,j)}\bigl(1-c(i,j)\bigr)\,x_{ij}\Bigr)$$

The exact solver is CP-SAT, the constraint programming solver in Google OR-Tools, run with a 60-second wall-clock limit, a 30-second deterministic limit and one worker.

### 3.5 Complexity

The complete model has a minimum roster and lets a player hold several games that do not overlap (Sections 3.2 and 3.4). Without a minimum roster, and with each player in at most one game, the problem is a min-cost flow problem. The network is a bipartite transportation problem, and an exact min-cost flow solver returns the optimum in polynomial time. This one-game special case of the complete model is polynomial. We keep it separate from the hardness result below, which needs the minimum roster. The greedy baseline B3 that the experiments use is not an exact method, and it makes no optimality claim.

With a minimum roster, the problem is no longer a pure flow problem. The minimum roster is an all-or-nothing lower bound, which a standard flow formulation does not express.

The decision problem is this: given an instance and an integer $q$, can at least $q$ games be formed? For arbitrary explicit eligibility graphs this problem is NP-hard, by a polynomial reduction from three-dimensional matching. A three-dimensional matching instance has three sets $X$, $Y$ and $Z$ with $q$ elements each and a family $M$ of triples. It asks for a perfect matching, which is $q$ triples that together cover every element exactly once. The reduction builds an instance with $3q$ players, one for each element, and one game for each triple, so $|M|$ games. Every game has $L = U = 3$. All games share one time interval, so every pair of games overlaps and each player can hold at most one game. The eligibility graph is given explicitly, with $3|M|$ edges: each game is connected to the three players of its triple. A game forms exactly when all three players of its triple join it. The $3q$ players can fill at most $q$ games, so at least $q$ games can be formed if and only if the triples contain a perfect matching. An exact polynomial algorithm for the maximum number of formed games would therefore decide three-dimensional matching in polynomial time. Appendix B reports a software check of the construction on 47 small instances. The check is not a proof.

The reduction needs four assumptions. The eligibility graph is arbitrary and given explicitly, not built from distances or availability windows. All games share one time interval, so every player can hold at most one game. Every game has $L = U = 3$. The question asked is the maximum number of formed games (the first level of the objective in Section 3.3). It says nothing about eligibility from geometry, about games at different times, about rosters of other sizes, about the quality level of the objective, or about the repair after arrivals and cancellations.

Relation to lower-quota matching. When all games overlap in time, each player holds at most one game, and the problem is a many-to-one matching with lower and upper quotas on the games, the kind of setting that Arulselvan et al. (2018) study (Section 2.2). They show that it is NP-hard in the case mlq(2,3) (Theorem 1, p. 190) and that, for unit weights, no algorithm achieves a factor of $|P|^{1-\varepsilon}$, $(\sqrt{|A|})^{1-\varepsilon}$ or $u_{\max}^{1-\varepsilon}$ for any $\varepsilon > 0$ unless $\mathrm{P} = \mathrm{NP}$, even when every post has equal lower and upper quota and each applicant has at most two acceptable posts (Theorem 9, p. 202). Their hardness case has posts with lower and upper quota 3 (p. 190), as the reduction above does. They give polynomial algorithms when every post has at most two acceptable applicants or every upper quota is at most 2 (Theorems 2 and 3, pp. 190-191), and our reduction is outside both cases. Hardness, including hardness of approximation, was therefore already known for minimum-roster assignment where each player holds one game, and we do not claim minimum-roster NP-hardness as new. The reduction above is a standard one applied to our formulation, not a new general hardness result. Three things are specific to our formulation: several non-overlapping games per player, spatial and temporal eligibility, and event-driven recovery after arrivals and cancellations. The reduction uses none of the geometry and none of the event dynamics. It uses only the minimum roster, the overlap rule (to make every pair of games conflict) and an explicit eligibility graph. The hardness statement covers assignments in which travel between a player's games is not binding. The model checks only that a player's games do not overlap in time, and it measures distance in a straight line (Haversine) from the player's location to each game. Travel-time feasibility between consecutive games is not modeled and is outside this paper.

Two cases are unresolved here: eligibility from geometry alone, where an edge exists only when the distance is within the radius and the compatibility is at least $\tau$, and the overlap rule without a minimum roster. The hardness result above does not carry over to them automatically, because its reduction uses an explicit eligibility graph and a minimum roster. Any claim about them would need a formal proof.

## 4. Methods

### 4.1 Baselines

Four baselines run on each instance. B1 (nearest) processes players in a random order drawn from the seed. Each player joins the nearest open eligible game, and then any other open eligible game that does not overlap a game the player already holds. B2 (first come, first served) processes players in arrival order and assigns each to the earliest open eligible game. B3 (greedy minimum cost) takes eligible edges from lowest to highest cost, and accepts an edge when the game has room and the player holds no overlapping game. B4 (threshold greedy) works in two phases. First it fills the games with the largest gap to their minimum roster, taking the cheapest available player for each. Then it adds the cheapest remaining edges into games that have reached their minimum but not their maximum. All four respect the capacity and overlap rules, so they never violate a constraint.

B3-repair starts from the greedy B3 result and then moves players into games that are below their minimum, when a move keeps every other game feasible. A game is kept after repair only if it reaches its minimum. The repair is a heuristic with no optimality guarantee. We do not claim B3-repair as a contribution. It supplies the static assignment of LR (Section 4.4).

In the dynamic runs, each baseline follows one rule set. A cancellation removes the cancelling player from every game that has not kicked off. No other player moves, and no replacement search runs. An arriving player joins every open eligible game, in the baseline's own order, that does not overlap a game the player already holds. The order is by distance for B1, by kickoff time for B2, and by edge cost for B3 and B4. B3 and B4 first consider games that already have at least one player. A baseline never moves a player who is already in a game, so its churn is zero.

### 4.2 Exact benchmark

B5 is the CP-SAT model in Section 3.4. It reports whether each solve is optimal. A result is marked exact only when the solver returns OPTIMAL. Formation and quality gaps are computed only from exact results.

### 4.3 Slack-ordered greedy (SG), a reference start

SG is our earlier static method, and in this paper it serves only as a reference start. It ranks games by slack, the number of eligible players minus the minimum roster, and fills the hardest games first with the cheapest eligible players who hold no overlapping game. It then releases every game that stays below its minimum, retries the released games with the freed players, and fills the open places of formed games in order of edge cost. Ties are broken by player and game identifier, so SG is deterministic. SG forms fewer games than B3-repair and no more than the simple baselines (Section 6).

### 4.4 LR: local repair after arrivals and cancellations

LR is the method we propose. It starts from the B3-repair assignment (Section 4.1) and handles every later event with the repair procedure below, which changes only the games the event affects. SG uses the same procedure from its own start (Section 4.3), so the two differ only in the starting assignment.

When player i cancels at time t, the method removes i from every game that i holds with a kickoff after t. A game that has already kicked off is frozen, and a rejected cancellation (an unknown player, or a player with no later game) leaves the assignment unchanged. The player is then marked ineligible for any later assignment in that run.

A cancellation can affect several games, because a player may hold several games that do not overlap. The method repairs the affected games one at a time, in order of game identifier. Each repair starts from the roster that the earlier repairs left. A player added to one game can change which candidates are free for the games repaired after it, so a later game is checked against the current roster and not the roster before the event. Assignment disruption (algorithmic churn, Section 7.3) and reassignments are counted once for the whole event.

For each affected game j that falls below its minimum roster, the method builds a candidate list. A candidate is a player who has arrived by time t, is not ineligible, has an eligible edge to j, and is not already in j. There are two kinds of candidate. A case (a) candidate holds no game that overlaps j. It joins j and leaves nothing. A case (b) candidate holds exactly one game k that overlaps j. It may move from k to j only if k has not kicked off and k would still have at least its minimum roster after the move. A candidate who holds two or more overlapping games is excluded. Each candidate receives a score. The score of a case (a) candidate is

$$\operatorname{score}(i)=1-c(i,j)-\gamma$$

The score of a case (b) candidate is

$$\operatorname{score}(i)=\bigl(1-c(i,j)\bigr)-\bigl(1-c(i,k)\bigr)-2\gamma$$

Candidates are added in order of score, with ties broken by player identifier, until $j$ reaches its minimum or the list is empty. The list is rebuilt after each move. A game that still falls short is added to a pending set and is retried only when a new arrival occurs before its kickoff. Players already moved into it stay there (Section 7.3).

Arrivals follow the same locality rule. A new player or game triggers the same procedure on the games with a later kickoff that share an eligible edge with the new entity, and on the games still pending from earlier events. On an arrival, the method also fills each formed game in scope up to its capacity, adding eligible players who do not overlap the game, in order of cost. Every move keeps eligibility, capacity, overlap and donor viability, so the recovered assignment is feasible by construction. The method uses no randomness, and all ties are broken by identifier.

Algorithm 1 gives the event procedure. Each event is handled one at a time, and only the games it can affect are changed.

```text
Algorithm 1  Local repair (LR)
state: assignment x, ineligible players, pending set D
input: one event (a cancellation, a player arrival or a game arrival) at time t
output: the pairs added and removed, one entry for each affected game (its roster
        before and after repair, the recovery time), churn and reassignments for the event

handle(state, event):  return handle_cancel(state, event) if event.kind = cancel
                       else handle_arrival(state, event)
```

```text
Algorithm 1 (continued)  Cancellation handling

handle_cancel(i, t):
 1  if i unknown  or  i holds no game with s_j > t:
        reject; record accepted = false with the reason; x unchanged
 2  x⁰ ← x
        remove (i, g) for every game g that i holds with s_g > t;
        mark i ineligible
 3  F ← the games i held with s_g > t, in ascending game id
 4  for each game j in F, in that order:
        record n_j before the event
        if n_j ≥ L_j:
            no change to x;  D ← D \ {j}
        else:
            if replacement after cancellations is enabled:
                recover_game(state, j, cancelling = i)
            if n_j ≥ L_j:  recovered_at_s ← t;  D ← D \ {j}
            else:          keep remaining players in x;  D ← D ∪ {j}
        record n_j after the repair and recovered_at_s for game j
 5  churn, reassignments ← churn_counts(x⁰, x, exclude = i)   # once per event
    return the event record
```

```text
Algorithm 1 (continued)  Arrival handling

handle_arrival(entity, t):            # a player or a game arrives at t
 1  x⁰ ← x
 2  scope ← { games with s_j > t sharing an eligible edge with entity } ∪ D
 3  for j in scope sorted by id, with n_j < L_j:
        recover_game(state, j, cancelling = none)   # arrivals always repair
 4  fill_scope(state, scope, t):
        for each formed in-scope game j (n_j ≥ L_j, n_j < U_j), add eligible
        non-overlapping players by ascending (c_pj, player_id) up to U_j
 5  for j in D with s_j > t and n_j ≥ L_j:  recovered_at_s ← t;  D ← D \ {j}
 6  churn, reassignments ← churn_counts(x⁰, x, exclude = none)
    return the event record
```

```text
Algorithm 1 (continued)  Subroutines of LR

candidate_set(state, j, cancelling):
    the case (a) and case (b) candidates of Section 4.4, with their scores,
    sorted by (−score, player_id)

recover_game(state, j, cancelling):
    while n_j < L_j:
        Cand ← candidate_set(state, j, cancelling)      # recomputed each move
        if Cand empty: break
        take the first candidate p;  if p has a donor game k: remove (p, k)
        add (p, j)

churn_counts(before, after, exclude):
    churn          = #players ≠ exclude whose held-game set changed
    reassignments  = #churned players who gained or changed a game

at kickoff s_j:  j is frozen and its formed status is recorded
```

### 4.5 Feasibility properties of LR

The repair procedure of LR keeps five properties after every event. Each follows from the rules of that section.

1. Eligibility. A player joins a game only through an eligible edge, and a player who cancels is never assigned again in that run.
2. Capacity. Replacement adds players only while a game is below its minimum, which is at most its maximum, and the fill step stops at the maximum.
3. Overlap. A case (a) candidate holds no game that overlaps the target. A case (b) candidate holds exactly one and leaves it in the same move. A player who holds two or more overlapping games is not a candidate.
4. Donor viability. A player leaves a formed donor game only if the donor still has at least its minimum afterwards. The handler never moves a player in a way that drops a formed game below its minimum. A cancellation can still do that, and that is the loss the handler then tries to repair.
5. Kickoff freeze. The handler changes only games whose kickoff is later than the event time, and it never changes a game that has kicked off.

The properties follow from the rules and not from the data, so they hold on every event stream. They are feasibility properties, not optimality guarantees. Two regression tests cover a cancellation of more than one future game. One checks that a cancellation of two future games handles and counts each game. The other checks that the second future game is tracked and recovered. The handler may leave a game below its minimum when no valid candidate exists, and it then retries the game when a later arrival occurs before its kickoff.

The final runs check these properties. Table A7 (Appendix A.5) lists each check with the rows or events examined, the failures found and the result file. None of the 5,599 recovery rows, 1,200 static rows or 1,500 exact rows has an ineligible, over-capacity, overlapping or duplicate assignment. The recovery run logged 1,036,434 events, 766,989 cancellations and 269,445 arrivals, counted once for each method and seed. Replaying the events of each row from its starting assignment reproduced the final assignment in all 5,599 recovery rows, and no logged event added or removed a player in a game that had already kicked off. The donor audit logged 28,946 removals of a player other than the canceller from a game, over all methods, and every one came from a game that had not kicked off. Of these, 3,148 came from a game that was still formed after the direct effect of the event, and none of those games was left below its minimum. The other 25,798 came from games that were already below their minimum, where donor protection does not apply.

Two checks are enforced but not counted in the final runs. Every handler skips a player it has marked ineligible, so a cancelled player is never assigned again, and the three competitors also check this after every event. The per-event checks of eligible edge, capacity, overlap and no addition after kickoff also stop the run when they fail. A failure stops the run, so every completed run passed these checks, but the number of assignments they examined was not recorded. For LR we counted them afterwards, by replaying its 400 replications of the final recovery run on the same seeds and code. The replay reproduced the saved lost games, restored games, churn and donor moves on every seed. It found no failure in 3,304 added pairs (eligibility, arrival time, cancelled player and duplicate), 9,084 added or removed pairs (kickoff), 705,876 game rosters (capacity) and 316,969 pairs of a player's games (overlap), summed over events.

The robustness runs (Section 5.6) count the checks that the final runs enforce without counting. Table A7 gives the totals over their 30,000 replications on seeds 1700 to 1899. The eligibility, capacity, overlap, duplicate, arrival, cancelled-player, kickoff-freeze and donor checks found no failure. In 41,762 accepted cancellations the player left two or more future games at once, 83,949 games in all, and these events are among those checked.

The three competitors of Section 4.8 enforce the same donor and kickoff rules and also have no violation, so these properties are shared by every repair method in the study.

Illustrative example. This constructed case comes from the software tests and is not a result of the experiments. The second regression test builds it. Game g1 kicks off at 18:00 and game g3 at 20:00, and each has a minimum roster of 2 and a maximum of 3. They do not overlap, because g1 ends when g3 starts. Player p1 holds both games, p2 also holds g1, and p3 also holds g3. Player p4 holds no game and is eligible for g3 only. At 17:00, p1 cancels. The method removes p1 from g1 and from g3, so each game has one player and is below its minimum. It repairs the games in id order. For g1 there is no candidate, because p3 and p4 have no eligible pair with g1, so g1 stays at one player and goes to the pending set. For g3, p4 is a case (a) candidate, because p4 holds no game. p4 joins g3, which reaches its minimum of 2 and recovers at 17:00. The result is g1 with p2 only (pending) and g3 with p3 and p4. No player who held a game moved, so churn is 0, and p4, who had no game before, counts as a recruit and not as churn.

A second constructed case shows a donor move, and we ran it through the handler. Game g1 (18:00 to 19:00) overlaps game g2 (18:30 to 19:30). Game g1 holds p1, p2 and p6 and has a minimum of 3. Game g2 holds p3, p4 and p5 and has a minimum of 2. Only p5 is eligible for both. At 17:00, p1 cancels and g1 has two players. The one candidate is p5, a case (b) candidate, because g2 keeps two players without p5. p5 moves, g1 reaches 3, g2 has 2 and churn is 1. If the minimum of g1 were 4, p5 would still move, g1 would stay short and churn would still be 1.

### 4.6 Computational cost of LR

This section bounds the work of one event. We read the cost of each step from the implementation as written and assume no ideal data structure. The variants of Section 4.7 change only the choice rule.

Terms. $|P|$ is the number of players, $|G|$ the number of games and $|E|$ the number of eligible edges. $d$ is the largest number of eligible players of any one game. $k$ is the largest number of future games that one player holds. $a$ is the number of games that one event affects: at most $k$ for a cancellation, and at most $|G|$ for an arrival. $A \le |E|$ is the number of assignments held at the time, $|O| \le |G|^2$ the number of pairs of overlapping games, and $L_{\max}$ the largest minimum roster of any game.

Candidate generation for one game finds the game's eligible edges with one pass over all $|E|$ edges, $O(|E|)$, and then makes one entry for each eligible player, at most $d$. For each entry the arrival time and the ineligible set are $O(1)$ lookups, and the games the player holds are found by a scan of the whole assignment, $O(A)$. The overlap test for each of the player's at most $k$ games scans the whole list of overlapping pairs, $O(|O|)$ each. A case (b) candidate also needs the donor's roster size ($O(A)$), the donor's minimum roster ($O(|G|)$) and the donor's edge cost ($O(|P|+|G|)$). The donor viability checks are part of this step. One candidate therefore costs $O(|E| + |P| + k|G|^2)$, and the whole list costs $T = O\bigl(|E| + d(|E| + |P| + k|G|^2)\bigr)$. Sorting costs $O(d \log d)$, which is smaller than $T$. A game below its minimum needs at most $L_{\max}$ moves and the list is rebuilt before each move, so repairing one game costs $O(L_{\max}\, T)$.

A cancellation first finds the canceller's games, copies the assignment and counts churn, $O(|P| + |E|)$ in all, and then repairs each of its $a$ affected games in turn, $O(a\, L_{\max}\, T)$. An arrival's scope is the games that share an eligible edge with the new player plus the pending set, each at most $|G|$. Each scope game below its minimum is repaired as above, and each formed scope game is filled with one pass over all $|E|$ edges, a sort and up to $d$ candidate checks. The arrival therefore costs $O(|G|\, L_{\max}\, T)$.

For one event, the cost of a cancellation is $O\bigl(a\, L_{\max}\, d\,(|E| + |P| + k|G|^2)\bigr)$ with $a \le k$, and for an arrival it is the same with $|G|$ in place of $a$. The bound assumes constant-time dictionary and set lookups, $d \ge 1$ and $k \ge 1$. Because $d \le |P|$, $|E| \le |P||G|$, $k \le |G|$ and $L_{\max} \le |P|$, it is polynomial in $|P|$ and $|G|$. It is an upper bound read from the code as written, not proved tight, and it is not the best possible cost of the repair rule. Several steps cost more than the rule needs: the edge pass scans all $|E|$ edges to find the edges of one game, roster sizes and a player's games are found by scanning the whole assignment, overlap tests scan all overlapping pairs where a hash lookup would do, and the id arrays are rebuilt on every edge-cost lookup.

Measured values. In the final runs, at 500 players and 10 games, the eligibility graph has on average 128.3 edges (77 to 191) and 2.7 pairs of overlapping games (at most 11) over the 200 seeds at p = 0.30. The slowest replication of LR took 0.100 seconds (Table 8), and its mean handler time per event at p = 0.30 was 3.31 × 10⁻⁵ seconds (Table 9). The robustness runs add sizes from 250 to 2,000 players (Section 7.7 and Figure 2). Five sizes on one machine show how runtime grew there, and we fit no growth rate to them. These are measurements, not a complexity result, and they do not change the bound. Global-CP and Rolling solve the CP-SAT model of Section 3.4 at each solve. That model is for the NP-hard problem of Section 3.5, so we do not expect a polynomial worst-case bound for those solves.

### 4.7 Variants and controls of LR

Three variants replace only the cancellation step of LR, so they isolate the choice rule. LR-NER (nearest eligible replacement) uses case (a) candidates only and adds the one with the smallest distance. LR-GR (greedy replacement) also uses case (a) candidates only and adds the one with the lowest edge cost. LR-BLR (bounded local reoptimization) takes the ten best candidates by score and tries every set of at most two changes. It selects the feasible set with the fewest changes, then the largest total score, then the smallest sorted player identifiers. All three share the arrival handling and the pending set with LR.

Two controls change one feature of LR. The arrival-only control removes replacement after cancellations and keeps repair after arrivals. The cancellation-only control removes repair after arrivals and keeps replacement after cancellations.

SG uses its own static assignment (Section 4.3) and the same handler. The four baselines B1 to B4 use their own static assignments and have no repair step. A comparison of LR with the baselines therefore combines the effect of the starting assignment with the effect of the repair.

### 4.8 The recovery competitors

We implemented three competitors, each a common alternative to local repair: greedy repair under lower quotas over the whole assignment (LQ-Greedy), global reoptimization after each cancellation (Global-CP), and rolling-horizon reoptimization (Rolling). In the literature we reviewed we found no published recovery method for this model that we could reuse (Section 2.6), so each competitor is our own implementation of its mechanism, adapted to the model of Section 3. None is a published method of any cited author, and Global-CP is a benchmark, not a contribution. Global-CP and Rolling solve the CP-SAT formulation of Section 3.4 exactly within their scope, with the fixings each event requires: all games that have not kicked off for Global-CP, and the games that kick off within the horizon for Rolling. All three start from the same B3-repair assignment as LR, and they receive the same event stream. On every event they first apply the direct effect of the baseline B3 (Section 4.1). A cancellation removes the cancelling player from every game that has not kicked off and marks the player ineligible, and an arrival places the player into every open eligible game that does not overlap a game the player holds. They then add one repair step.

- LQ-Greedy is motivated by greedy methods for lower-quota matching, such as the greedy approximation algorithm of Arulselvan et al. (2018, Algorithm 1, p. 200). It is not their algorithm. After each event it repeats the repair step of B3-repair over the whole assignment. It takes players who are free, who are in games below their minimum, or who are surplus in formed games, and it repeats until no further game can be filled. It has no tunable parameter.
- Global-CP runs one global CP-SAT reoptimization after each cancellation. It maximizes the number of formed games and then the total quality, as in Section 3.4. It runs no solve on an arrival. Its limits are 60 seconds of wall-clock time, 30 deterministic seconds and one worker, the same limits as the exact benchmark of Section 3.4. Its solver status counts and the fact that objective values were not logged are reported in Section 7.
- Rolling runs the same reoptimization after an event when it is the first event or at least Delta minutes have passed since the last attempt, and arrivals count as events. It lets only the games that kick off within H minutes of the event change. We chose H = 120 minutes and Delta = 30 minutes on development seeds 1300 to 1309 at p = 0.30 from a grid of H in {30, 60, 120} and Delta in {15, 30, 60}. The rule was the highest mean per-seed recovery rate, then the lowest mean runtime, then the smaller H, then the smaller Delta. Two grid points tied on recovery rate, and the runtime tie-break selected H = 120 and Delta = 30. Appendix A.2 records an earlier tuning attempt that was stopped.

Donor protection applies to every competitor: a player may leave a formed game only if the game stays at or above its minimum roster, and games that have kicked off are never changed. The runtime we report is the end-to-end runtime of one replication on the same simulator and machine. Each replication runs in a fresh process with a limit of 300 seconds, and a replication that times out has no row and is not imputed.

### 4.9 Simulator

Each dynamic run is a discrete-event simulation built on SimPy. Before any method runs, the simulator samples the whole event stream for a seed: arrival times, arriving players, cancellation decisions and cancellation times. Every method then receives the same stream, so comparisons are paired. Arrivals run from 180 minutes before the earliest kickoff to the latest kickoff, at a rate of 0.0063 players per minute. In the baseline arrival pattern, arrival times form a homogeneous Poisson process, with independent exponential gaps between arrivals. Arriving players are placed uniformly at random in the rectangular study area around San Francisco (latitude 37.70 to 37.83, longitude 122.52 to 122.36 west). This simplified inflow does not apply the city and land restriction used for the initial players, and about 41 percent of arrival locations fall outside the city's land. All methods receive the same arrivals. Cancellation times are uniform over the period from a player's arrival to the latest kickoff, and cancellations are independent of each other. Events with the same time are ordered by type and entity identifier. Times are integer seconds, and each game's roster is frozen at its kickoff. LR and the three competitors start from the B3-repair assignment at time 0, and SG starts from its own static assignment.

## 5. Experimental design

### 5.1 Instances

Every instance is a synthetic San Francisco instance. Initial players and fields lie inside the city boundary and on land. Each seed draws eight real pitches from 97 OpenStreetMap pitches. Initial players live in four residential clusters. Each cluster center falls in a census block group chosen with probability proportional to its population, and players are spread around the centers with a standard deviation of 2 miles and redrawn until they fall on land in the city. Games are 5v5, 7v7 or 11v11, with minimum and maximum rosters of 8 and 10, 11 and 14, and 18 and 22, in shares of 0.4, 0.4 and 0.2. Games last 60, 90 or 120 minutes over a seven-day horizon. Player availability uses the medium preset: each initial player has one window, on a day drawn uniformly from the seven, with a start time uniform between 06:00 and 20:00 Pacific time and a length uniform between 120 and 240 minutes. The window of an arriving player starts at arrival and has the same length distribution. The eligibility radius is 10 miles, the time threshold $\tau$ is 0.5, the distance weight $\alpha$ is 0.5, and $\gamma$ is 0.

The recovery run uses 500 players and 10 games. The static run uses 500 players with 10 games and 250 players with 25 games. The exact grid uses five sizes from 50 players with 5 games to 300 players with 30 games. We chose 500 players after a pilot at 100 players produced almost no games, so the density is a choice and not a neutral default.

### 5.2 Seeds and runs

We fixed the code, the configurations and the success rules, and recorded them with SHA-256 hashes, before any confirmatory seed ran. The runs used Python 3.13.13, OR-Tools 9.15.6755, NumPy 2.4.6, SciPy 1.18.1, SimPy 4.1.2, pandas 3.0.3 and statsmodels 0.15.0. The seeds fall in three ranges that do not overlap. Development, meaning method choices and parameter tuning, used seeds 1300 to 1329. The confirmatory static and exact runs used 1400 to 1499, and the recovery run used 1500 to 1699. No final seed was used during development.

The final static run has two sizes, 500 players with 10 games and 250 players with 25 games, with 100 seeds each and six methods (B1 to B4, B3-repair and SG). The final exact grid has five sizes, with 100 seeds each, one timed B5 solve per seed, and the methods B5, B3-repair and SG. The final recovery run has cancellation probabilities 0.20 and 0.30, 200 seeds, and fourteen methods in one run. The statistical procedures are those of Section 5.3.

### 5.3 Statistics

Tests are paired by seed. Wilcoxon signed-rank tests compare two methods, and Holm correction is applied within each family of Section 5.4. Effect sizes are matched-pairs rank-biserial correlations $r$:

$$r=\frac{T^{+}-T^{-}}{T^{+}+T^{-}}$$

where $T^{+}$ and $T^{-}$ are the sums of the ranks of the positive and negative seed differences. The value runs from -1 to 1, and a positive value means the first-named method has the higher value on the paired seeds. The 95 percent intervals for the mean difference and for r are bias-corrected and accelerated (BCa) bootstrap intervals over the paired seed differences, with 9,999 resamples. The interval describes the size of the effect, and the Holm p-value tests whether the effect is zero after correction, so the two can disagree. When every seed difference has the same sign, r is at an end of its range and its interval can be undefined. The tables mark that case as not defined. Metrics are bounded rates or counts, so the tests are non-parametric.

The recovery rate on a seed is the share of lost games that are restored (defined in Section 7). Every test in this paper uses the mean per-seed recovery rate, with seeds paired between methods. The pooled recovery rate is descriptive and is not tested.

We use four counts for the seeds of a recovery comparison, and we use these names in Sections 5 and 7 and in the tables.

- Generated seeds: the seeds drawn for a cancellation probability. Each has 200.
- Raw rows: the generated seeds on which a replication produced a result. Each method has 200 raw rows, except Global-CP at p = 0.20, which has 199.
- Defined seeds: the raw rows with at least one lost game. The recovery rate is defined only on these seeds. This is the count that we compare with the reliability threshold.
- Paired seeds: the seeds that are defined for both methods of a pair. This is the count that a paired test uses.

The recovery rate is undefined, not zero, on a seed with no lost game. Such a seed is left out of the mean per-seed recovery rate and of every paired test, and it adds nothing to the pooled recovery rate, because it has no lost games to count. How many seeds have no lost game depends on the cancellation probability and on how many games a method loses. For LR, 7 of 200 raw rows at p = 0.30 and 34 of 200 at p = 0.20 have no lost game. For Global-CP the counts are 51 of 200 raw rows at p = 0.30 and 83 of 199 at p = 0.20.

A recovery comparison counts only when both methods have at least 168 defined seeds. We call this the reliability threshold. It is an 84 percent share (168/200 = 0.84), about the same as the rule of 25 of 30 seeds (25/30 = 0.833) that we used in the earlier 30-seed runs, and we chose it before the run. We did not derive it from a power calculation or a simulation before the run. After the runs we made a sensitivity calculation, which is post hoc. Two methods with at least 168 defined seeds of 200 have at least 136 paired seeds. With 136 pairs, a two-sided Wilcoxon signed-rank test at the strictest Holm level of a four-test family (0.0125) detects a standardized paired difference of about 0.29 with 80 percent power (normal approximation, efficiency 3/π). For the spread of the paired differences at p = 0.30, this is 0.08 to 0.13 in recovery rate. The calculation shows what a comparison at the threshold can detect. It does not show that 168 is better than another value, and the observed differences are not normally distributed. It protects against a recovery comparison that rests on a small, selected subset of seeds, because a seed counts only if the method lost at least one game on it. The threshold is unchanged. Results below it are still reported, each with its counts, and none are dropped. Section 5.6 applies the same rule to every setting of the robustness runs.

A pre-set family is a group of tests with a success rule that was fixed before the run (Section 5.4). The caption of each results table and of Figures 1 and 2 starts with one of five labels.

- Confirmatory: a pre-set family whose success rule was met.
- Claim not supported: a pre-set family whose success rule was not met.
- Exploratory: the comparison did not meet the reliability threshold, or no rule was set before the run.
- Post hoc: added after the results were known.
- Descriptive: summary values or uncorrected p-values, with no rule set before the run.

The recovery run as a whole is recorded as exploratory (Appendix A.1), because it contains the p = 0.20 results. A confirmatory label on a table refers to that table's pre-set family only.

Holm correction is applied only within each pre-set family. All other p-values in the paper are uncorrected and are not established findings. Many uncorrected tests raise the chance that some small p-values arise by chance. The paper has 19 uncorrected p-values: Table A2 has 10, Table A3 has 6 and Table A4 has 3. Tables A5 and A6 also show Holm-corrected p-values, but their tests are not pre-set families that met their rule. Table A5 was added after the results were known, and Table A6 comes from a result below the reliability threshold, so neither is confirmatory evidence.

Rates are shown to three decimals, minutes to whole minutes, and p-values to two significant figures. Counts are exact. A number in parentheses is the count of seeds on which the metric is defined. "Undefined" means that no seed in the setting defines it.

### 5.4 Success rules

The success rules were fixed before the runs. The static family has two tests, B3-repair minus SG in formation rate at each size. It is supported only if both mean differences are positive, both Holm p-values are below 0.05, all 100 paired seeds exist at each size, and no primary run failed. The rule makes no statement about B3-repair against any other start. The recovery primary family has four tests at p = 0.30, LR minus each of B1 to B4 in mean per-seed recovery rate. It is supported only if all four mean differences are positive, all four Holm p-values are below 0.05, and LR and all four baselines have at least 168 defined seeds. The mechanism family has three pairs at p = 0.30, LR against LQ-Greedy, Global-CP and Rolling. A pair is supported only if the mean difference is positive, the Holm p-value is below 0.05, and both methods meet the reliability threshold of 168 defined seeds. A claim that LR beats all competitors needs every pair. The runtime family has the same three pairs. A pair is supported only if the mean paired difference in runtime is negative, the Holm p-value is below 0.05, and both methods have 200 raw rows with a non-missing runtime. Failures and timeouts are disclosed and not imputed.

Results at p = 0.20 are exploratory. Appendix A gives the evidence labels, every deviation from the plan and the results at p = 0.20.

### 5.5 Scope of the experiments

The final runs of Sections 6 to 8 use one setting: four population-weighted residential clusters, one constant arrival rate, cancellation times spread uniformly, $\tau = 0.5$ and $\gamma = 0$, with 500 players and 10 games in the recovery run. The robustness runs of Section 5.6 change these factors one at a time. Neither set of runs uses road distances, travel time between a player's games, player preferences or skill, or real cancellations. All claims apply to assignments in which travel between a player's games is not binding.

### 5.6 Robustness experiments

The robustness runs repeat the recovery comparison in 21 settings: the baseline setting and 20 settings that each change one factor of it. We use the name robustness runs to keep them apart from the three final runs of Sections 6 to 8. The baseline setting is the p = 0.30 setting of the recovery run: 500 players, 10 games on 8 fields, $\tau = 0.5$, $\gamma = 0$, four residential clusters, a constant arrival rate and cancellation times spread uniformly. The factors and their values are as follows.

- Time threshold: $\tau = 0.75$ and $\tau = 1$.
- Churn-penalty weight: $\gamma = 0.5$, $1$ and $2$.
- Cancellation probability: p = 0.10, 0.20, 0.40 and 0.50.
- Size: 250 players with 5 games, 250 with 10, 1,000 with 10, 1,000 with 20 and 2,000 with 40, with 8 fields for every 10 games.
- Placement of the initial players: uniform over the city's land, and near the fields, where each player is drawn around a field that hosts a game with a spread of 0.5 miles. Both keep the baseline's games, fields and availability windows, and only the initial players move.
- Arrival pattern: peak-hour arrivals, whose rate follows the number of games that kick off in the next 120 minutes, and bursty arrivals, which come in groups of five players on average within 10 minutes. Both keep the expected number of arrivals of the baseline, except that bursty arrivals after the last kickoff are dropped.
- Cancellation pattern: near-kickoff cancellations, placed in the 60 minutes before the earliest kickoff of a game the player is eligible for, and correlated cancellations, where each game is hit by a shock with probability $\rho = 0.5$ and each eligible player then cancels with probability 0.5 in the hour before its kickoff, on top of the independent cancellations.

Arriving players are placed as in the baseline in every setting. The arrival rate is the same in every setting, so the size settings also change the number of arriving players per initial player.

Methods. The four baselines, LR, SG, LQ-Greedy and Rolling run in every setting except the three $\gamma$ settings, where only LR and SG run, because $\gamma$ enters only their repair. Global-CP is left out because of its few defined seeds and long runtimes in the final run (Sections 7.2 and 7.4). Rolling keeps H = 120 and Delta = 30 minutes, which were tuned only at the baseline setting.

Seeds and pairing. Every setting uses seeds 1700 to 1899, which no earlier run used. On each seed every method gets the same instance and event stream, so comparisons within a setting are paired by seed. Every setting shares its seeds with the baseline setting, so a change from the baseline is paired too. The runtime of a replication is measured as in Section 4.8, with a limit of 300 seconds, raised to 900 seconds at 2,000 players and 40 games (Appendix A.2).

Reliability threshold. The rule of Section 5.3 applies to every setting unchanged. A comparison is a reliable comparison only when both methods have at least 168 defined seeds of the 200. A pilot on development seeds estimated how often each setting has a lost game. Where it projected a shortfall and at most 600 seeds could reach 168 defined seeds, the setting got extra seeds from 1900 upward: 50 for $\tau = 0.75$, p = 0.20 and uniform placement, and 300 for $\tau = 1$ and 250 players with 10 games. On all seeds of these settings we report a separate analysis that asks for at least 168 defined seeds out of 250 or 500. That is a weaker rule than 168 of 200, because the same count is spread over more seeds. It is exploratory and does not change the label of a setting on its 200 seeds. At p = 0.10 and at 250 players with 5 games the pilot projected that even 600 seeds would not reach 168, so these settings have no extra seeds and stay below the threshold.

Statistics. Within each setting the tests repeat Section 5.3: paired Wilcoxon tests of LR against each of the seven other methods (against SG only in a $\gamma$ setting), with Holm correction over the comparisons of that setting and no correction across settings, and BCa intervals with 9,999 resamples. Changes from the baseline setting are paired differences with BCa intervals and uncorrected p-values, and they are descriptive.

Reading rules. Four rules say when an advantage of LR in the final run counts as holding in a setting.

- Repair: holds when LR minus each of B1 to B4 in mean per-seed recovery rate is positive with a Holm p below 0.05 and all four comparisons are reliable comparisons; does not hold when all four are reliable and one fails; not assessable when one is not reliable.
- Disruption: holds against each of LQ-Greedy, SG and Rolling when LR's churn per restored game is lower and the BCa interval of the paired difference in churn per run lies below zero.
- Runtime: holds against each of LQ-Greedy and Rolling when the BCa interval of the paired difference in runtime lies below zero.
- Ranking: the order of LR and another method has changed when the intervals of their difference in the setting and in the baseline setting both exclude zero with opposite signs, has not changed when both exclude zero with the same sign, and is not determined otherwise.

We fixed the settings, methods, seeds, extra-seed rule, threshold, reading rules and evidence labels in a dated written plan before any of the seeds 1700 to 1899 was run, so no rule was chosen after the results were seen. Every result of the robustness runs is exploratory, and a reliable comparison is still exploratory. A setting where a rule does not hold shows a condition in which LR's advantage weakens. The experiments isolate no cause. No robustness result changes a label of Sections 6 to 8.

## 6. Results: the static start

The final static run used seeds 1400 to 1499 at 500 players with 10 games and at 250 players with 25 games, with 100 seeds per size and no failures (Table A9). Before the run, a candidate extension of B3-repair that adds local search was tested on development seeds 1300 to 1329. It did not improve on B3-repair: its mean paired difference was 0 at both sizes, and it improved 0 of 30 seeds at each size. We therefore use B3-repair as the static method. It is a simple heuristic, and we do not claim it as a contribution.

B3-repair forms the largest share of games at both sizes (Table 2, where defined seed counts are in parentheses if below 100). SG forms a smaller share than every baseline at 500 × 10, and about the same share as B1 and B3 at 250 × 25. B3-repair has a lower fill rate than SG, which means its formed games are less full.

Table 2. Descriptive. Mean formation rate and fill rate in the final static run (100 seeds per size). Seeds 1400 to 1499.

| Method | Formation 500 × 10 | Formation 250 × 25 | Fill rate 500 × 10 | Fill rate 250 × 25 |
|---|---|---|---|---|
| B1 | 0.492 | 0.069 | 0.960 | 0.890 (86) |
| B2 | 0.502 | 0.101 | 0.970 | 0.897 (94) |
| B3 | 0.483 | 0.066 | 0.959 | 0.892 (83) |
| B3-repair | 0.547 | 0.129 | 0.932 | 0.844 |
| B4 | 0.527 | 0.122 | 0.948 | 0.866 (99) |
| SG | 0.477 | 0.066 | 0.966 | 0.890 (84) |

The comparison fixed before the run is B3-repair against SG (Table 3). The mean difference is positive at both sizes, both Holm p-values are far below 0.05, and all 100 paired seeds exist at each size with no failure. The success rule for this family is met. At 250 × 25 no seed has SG ahead (82 wins, 18 ties, 0 losses), and the BCa interval for the rank-biserial r is not defined there.

Table 3. Confirmatory. Static primary family: B3-repair minus SG in formation rate. Holm correction over two tests. Seeds 1400 to 1499.

| Size | Mean difference | 95% BCa interval | Holm p | Rank-biserial r (95% CI) | Wins/ties/losses | Seeds |
|---|---|---|---|---|---|---|
| 500 × 10 | +0.0700 | (0.0560, 0.0850) | 1.7 × 10⁻¹¹ | 0.947 (0.815, 1.000) | 57/41/2 | 100 |
| 250 × 25 | +0.0632 | (0.0544, 0.0720) | 2.7 × 10⁻¹⁵ | 1.000 (interval not defined) | 82/18/0 | 100 |

The secondary comparisons of B3-repair with each baseline (Table A2) are descriptive, with uncorrected p-values. B3-repair forms more games than B1, B2 and B3 at both sizes. Against B4 the gain is 0.0200 at 500 × 10 and 0.0064 at 250 × 25, the second with an uncorrected p of 0.017, and we do not treat the second as established.

Against SG, B3-repair has a higher total quality and a lower fill rate, so it forms more games with fewer players in each (Table A3). Its runtime is higher by 0.000345 seconds at 500 × 10 and by 0.000592 seconds at 250 × 25. Static runs take about 1 millisecond (B3-repair has a mean runtime of 0.001415 at 500 × 10 and 0.001044 at 250 × 25), and all static differences are below 1 millisecond, so the results support no speed claim.

## 7. Results: LR against baselines and competitors

The recovery run used seeds 1500 to 1699 (200 seeds), cancellation probabilities 0.20 and 0.30, and fourteen methods in one run.

A lost game is a game that had at least its minimum roster before a cancellation and fewer players than its minimum right after the cancellation removed the player. We count one lost game for each cancellation and each game it affects, so a game that falls below its minimum twice counts twice. A lost game is restored when its game is formed at its kickoff, that is, when the game has at least its minimum roster at the moment it is frozen. Which event brought the game back does not matter: it can be the cancellation event itself, a later arrival or the arrival rule of a baseline. A game that was back at its minimum for a while and fell below it again before kickoff is not restored, and both losses of a game that was lost twice are restored or not restored together. We use this one definition for every method. Section 7.6 gives measures that use other definitions. The recovery rate on one seed is the number of restored games divided by the number of lost games on that seed. It is defined on a seed only if the seed has at least one lost game. We report two summaries of it. The mean per-seed recovery rate averages the recovery rate over the seeds where it is defined, so each of those seeds has equal weight. The pooled recovery rate divides the total restored games by the total lost games over all seeds, so each lost game has equal weight, and seeds with many lost games count more. The mean per-seed recovery rate is the primary measure. Every statistical test in this paper uses it, with seeds paired between methods. The pooled recovery rate is descriptive and is not tested. Table 4 gives both, with the totals.

The two summaries differ because of this weighting. For LR at p = 0.30 the mean per-seed recovery rate is 0.477 and the pooled recovery rate is 0.515 (350 of 680 lost games). On the 31 seeds with one lost game, LR's mean per-seed recovery rate is 0.387, and on the 48 seeds with five or more lost games it is 0.548. Seeds with many lost games weigh more in the pooled rate, so the pooled rate is higher.

The run completed with one failure (Table A9): Global-CP at p = 0.20 on seed 1668 timed out at 300 seconds. We excluded that replication and did not impute it, so Global-CP has 199 raw rows at p = 0.20 and no pooled recovery rate over the full set of seeds there. We show it over the available rows. In every row with at least one lost game (4,730 rows), the recovery rate times the number of lost games equals the number of restored games, and 869 rows have no lost game, so the check does not apply. Donor viability failed in none of the 28 combinations of method and probability, so no method moved a player out of a formed game that was then left below its minimum. Global-CP had no failed solves. At p = 0.30 its 2,252 solves ended OPTIMAL 2,224 times and FEASIBLE 28 times, and the longest took 47.1 seconds against the limit of 60 seconds. A FEASIBLE solve returned a solution without a proof of optimality. The only stopping rules set in the solver are the two time limits, so they could have affected at most those 28 solves. Rolling's 23,366 solves at p = 0.30 all ended OPTIMAL. The objective values of the solves were not logged, so we cannot say how far a FEASIBLE solution was from optimal.

### 7.1 Recovery against the four baselines at p = 0.30

At p = 0.30 (Table 4), LR has a mean per-seed recovery rate of 0.477 on 193 defined seeds, and a pooled recovery rate of 0.515 (350 of 680 lost games). The four baselines have mean per-seed recovery rates of 0.196 to 0.254 and pooled recovery rates of 0.202 to 0.248. LR and all four baselines meet the reliability threshold of 168 defined seeds.

Table 4. Descriptive. Recovery rates at p = 0.30 (final recovery run, seeds 1500 to 1699). Each method has 200 generated seeds and 200 raw rows. Defined seeds are the raw rows with at least one lost game, and the threshold of 168 applies to them.

| Method | Defined seeds (of 200 generated) | Threshold of 168 | Mean per-seed recovery rate | Restored of lost games (pooled) | Pooled recovery rate |
|---|---|---|---|---|---|
| B1 | 177 of 200 | pass | 0.226 | 90 of 388 | 0.232 |
| B2 | 187 of 200 | pass | 0.254 | 101 of 407 | 0.248 |
| B3 | 179 of 200 | pass | 0.206 | 83 of 385 | 0.216 |
| B4 | 188 of 200 | pass | 0.196 | 90 of 446 | 0.202 |
| LR | 193 of 200 | pass | 0.477 | 350 of 680 | 0.515 |
| LR, no replacement after cancellations | 193 of 200 | pass | 0.423 | 236 of 563 | 0.419 |
| LR, no repair after arrivals | 193 of 200 | pass | 0.369 | 283 of 682 | 0.415 |
| SG | 181 of 200 | pass | 0.537 | 329 of 572 | 0.575 |
| LR-NER | 193 of 200 | pass | 0.477 | 350 of 675 | 0.519 |
| LR-GR | 193 of 200 | pass | 0.475 | 346 of 673 | 0.514 |
| LR-BLR | 193 of 200 | pass | 0.477 | 350 of 680 | 0.515 |
| LQ-Greedy | 190 of 200 | pass | 0.617 | 528 of 841 | 0.628 |
| Global-CP | 149 of 200 | fail | 0.095 | 35 of 298 | 0.117 |
| Rolling | 190 of 200 | pass | 0.547 | 263 of 476 | 0.553 |

In the primary paired tests of the mean per-seed recovery rate (Table 5), all four mean differences are positive and every Holm p-value is below 10⁻⁹, so the success rule for this family is met. The tests use the paired seeds, the seeds defined for both methods. LR here is the B3-repair start with the repair handler of Section 4.4. The baselines have no repair step and start from their own static assignments, so the differences combine the effect of the start with the effect of the repair. This is repair against no repair, and not one recovery method against another.

Table 5. Confirmatory. Recovery primary family at p = 0.30: LR minus each baseline in mean per-seed recovery rate. Holm correction over four tests. Rank-biserial r is positive when LR is higher.

| Comparison | Paired seeds | Mean difference | 95% BCa interval | Holm p | Rank-biserial r (95% CI) | Wins/ties/losses |
|---|---|---|---|---|---|---|
| LR vs B1 | 175 | +0.258 | (0.198, 0.318) | 1.2 × 10⁻¹² | 0.768 (0.610, 0.874) | 96/59/20 |
| LR vs B2 | 184 | +0.228 | (0.166, 0.289) | 2.6 × 10⁻¹⁰ | 0.653 (0.481, 0.787) | 100/60/24 |
| LR vs B3 | 179 | +0.292 | (0.236, 0.348) | 1.1 × 10⁻¹⁵ | 0.873 (0.730, 0.945) | 101/64/14 |
| LR vs B4 | 187 | +0.289 | (0.240, 0.342) | 1.1 × 10⁻¹⁷ | 0.919 (0.827, 0.968) | 107/68/12 |

Three secondary comparisons (Table A4) are descriptive, with uncorrected p-values, and are not part of the families fixed before the run. The arrival-only control, which removes replacement after cancellations, lowers LR's mean per-seed recovery rate by 0.053, and the cancellation-only control, which removes repair after arrivals, lowers it by 0.107. Both differences are clearly above zero, and the larger one is for repair after arrivals.

LR also has a lower mean per-seed recovery rate than SG from its own start. SG has a mean per-seed recovery rate of 0.537 on 181 defined seeds (pooled: 329 of 572 lost games), against 0.477 for LR. The paired difference on 180 paired seeds is -0.045 with an uncorrected p of 0.019. B3-repair forms more games at time zero than SG (Section 6), but that does not give a higher recovery rate. We compared only these two starts, so we do not know how LR's recovery depends on the start in general. The variants LR-NER, LR-GR and LR-BLR have mean per-seed recovery rates of 0.477, 0.475 and 0.477 and are not tested.

The comparison of LR with the baselines combines the start with the repair (Section 4.7). To look at the repair alone, we took the seeds on which the starting assignments of LR and baseline B3 are the same. LR starts from the B3-repair assignment and B3 from the greedy assignment, so the two starts are the same exactly when the repair step of B3-repair moved no player. This holds on 102 of the 200 seeds at p = 0.30, and both methods have a defined recovery rate on 94 of them. On these 94 paired seeds LR has a mean per-seed recovery rate of 0.544 and B3 has 0.240. LR is higher on 52 seeds, equal on 38 and lower on 4. Pooled over all 102 seeds, LR restores 189 of its 326 lost games and B3 restores 53 of its 229. This check was added after the results were known, so it is post hoc and descriptive, and we ran no test on it.

These 102 seeds are not a random sample of the 200. They look easier: on them both methods have higher mean per-seed recovery rates than on the other seeds (LR 0.538 against 0.415, B3 0.240 against 0.168, each over the seeds where the method is defined). The check therefore shows the effect of the repair handler on an identical start, and not the effect of the start itself.

### 7.2 Recovery against the three competitors

The mechanism family tests LR against each competitor (Table 6). No pair claim is supported, and no claim covers all competitors.

Table 6. Claim not supported. Mechanism family at p = 0.30: LR minus each competitor in mean per-seed recovery rate. Holm correction over three tests. A pair claim needs a positive mean difference, a Holm p below 0.05, and at least 168 defined seeds for both methods. Paired seeds are the seeds that are defined for both methods. The Global-CP row is also exploratory, because Global-CP has 149 defined seeds, below the reliability threshold.

| Comparison | Paired seeds | Competitor defined seeds | Mean difference | 95% BCa interval | Holm p | Rank-biserial r (95% CI) | Wins/ties/losses | Pair claim |
|---|---|---|---|---|---|---|---|---|
| LR vs LQ-Greedy | 190 | 190 of 200 | -0.139 | (-0.185, -0.097) | 9.4 × 10⁻⁹ | -0.707 (-0.836, -0.519) | 21/99/70 | not supported |
| LR vs Global-CP | 149 | 149 of 200 | +0.282 | (0.222, 0.344) | 1.7 × 10⁻¹² | 0.820 (0.661, 0.917) | 86/47/16 | not supported |
| LR vs Rolling | 190 | 190 of 200 | -0.068 | (-0.112, -0.027) | 6.2 × 10⁻⁴ | -0.400 (-0.592, -0.172) | 39/93/58 | not supported |

LQ-Greedy and Rolling both meet the threshold, and both have a higher mean per-seed recovery rate than LR (0.617 and 0.547 against 0.477), with Holm p-values of 9.4 × 10⁻⁹ and 6.2 × 10⁻⁴. They mark the other end of the trade-off: they restore a higher share of lost games, move more players and run longer (Sections 7.3 and 7.4). A higher rate is not always a higher count. Rolling restores 263 of its 476 lost games and LR 350 of its 680, so Rolling's pooled rate is higher (0.553 against 0.515) while its number of restored games is lower. LQ-Greedy is higher on both (528 of 841). The number of lost games differs between methods because only a formed game can be lost. The comparison with Global-CP is blocked by the threshold. LR is higher by 0.282 on 149 paired seeds, with a Holm p of 1.7 × 10⁻¹², but Global-CP has only 149 defined seeds of 200 and 168 are required. Global-CP has 200 raw rows at p = 0.30 and no failure, so the shortfall comes from the 51 raw rows with no lost game, where the rate is undefined. We show the difference and do not claim it, and we do not count it as a loss for the competitor. Global-CP's mean per-seed recovery rate is 0.095.

The low count of restored games for Global-CP has an explanation that comes from the formulation and not from a test. We read it from the code of Global-CP and of the exact model it reuses. At each cancellation, a game that has kicked off is fixed, and every other game is free: the solver may assign any player who has arrived and has not cancelled to any free game the player is eligible for, or leave the player unassigned. The model links each assignment variable $x$ to its game variable $y$ ($x \le y$), so a free game that cannot reach its minimum in that solve gets $y = 0$ and its players leave it. The objective counts formed games and then total quality. It does not ask for any particular game to be formed, so the solver may use the players of a lost game to form another game, and the model has no term for the number of players it moves. A free game that was still formed after the direct effect of the event keeps at least its minimum in the solve (donor protection), but a game that the cancellation pushed below its minimum has no such protection. The global solve runs after cancellations only. An arriving player gets only the direct rule of the baseline B3: the player joins the open eligible games that already have at least one player, if there are any, in order of edge cost, and otherwise joins the open eligible games without a player. A game that the solver has emptied is therefore passed over while any other open game has a player. LR instead keeps the partial roster of a lost game and retries the game after each later arrival before its kickoff.

The data of the final run agree with this explanation but were not collected to test it. At p = 0.30, Global-CP lost 298 games and restored 35, against 680 lost and 350 restored for LR. It ends a run with more formed games on average (4.02 against 3.84 for LR), which fits a solver that keeps the count of formed games but not the lost games themselves. Its churn is 38.90 per run against 0.96, which fits a model with no cost for moving players. In the donor audit, 7,252 of the 7,816 removals of a player by Global-CP came from games that were already below their minimum, that is, partial rosters that the solver emptied, and all 120 removals by LR came from formed games. Table 9 gives a viable-at-kickoff share of 0.095 for Global-CP against 0.454 for LR. Time limits are unlikely to explain the gap: 28 of 2,252 solves at p = 0.30 (1.2 percent) ended FEASIBLE. The final run has no direct per-game check, so we cannot exclude a small contribution, and we claim no proven cause.

A diagnostic on development seeds agrees with the explanation. We replayed Global-CP and LR at the baseline setting on the 10 development seeds 1300 to 1309 and recorded what happened to each lost game. This is development evidence, not a result of the final runs, and it tests nothing. Global-CP lost 16 games. Of these, 15 were empty at the end of their own cancellation event, and 2 were formed at their kickoff. LR lost 42 games, none was empty at the end of its event, and 21 were formed at their kickoff. Global-CP's solves emptied 59 games in all: 15 that had been formed before the event and 44 that were already below their minimum. Of the 445 players who left an emptied game, 19 were the cancelling players, 37 joined another game in the same event, and 389 joined no game in that event. Later arrivals put at least one player back into 31 of the 59 emptied games, and 2 of them were formed at kickoff. All 122 solves on these seeds ended OPTIMAL, and the longest took 0.009 seconds against the 60-second limit, so the time limit played no part there. The diagnostic covers 10 seeds at one setting and does not show how much each point contributes in the final run.

### 7.3 Recovery against disruption

Recovery is one side of the comparison. The other is assignment disruption (algorithmic churn): how many already-assigned players a method moves to achieve it. For each event, it is the number of players other than the cancelling player who held at least one game before the event and whose set of games changed, whether a game was added, removed or swapped. Players who held no game before the event and join one are recruits, not churn. Churn per run is the sum over the events of a run. Churn counts moves made by the algorithm. It does not measure how players feel about a move or how much a move costs them, and different moves can cost players different amounts. Player preferences are future work.

Table 7 gives both sides at p = 0.30 for LR, SG, the three competitors and the four baselines, with a Pareto comparison in its last column. Churn per restored game divides a method's total churn by its total restored games over the 200 seeds. The two runtime columns are the mean and the maximum over the 200 replications of a method. The Pareto comparison uses three measures: the mean per-seed recovery rate (higher is better), the mean churn per run (lower is better) and the mean runtime (lower is better). Method A dominates method B when A is at least as good as B on all three measures and strictly better on at least one, and a method is non-dominated when no other method dominates it. We compared the unrounded values with no tolerance. We added the table and the comparison after the results were known, so both are post hoc and descriptive. The comparison is not a test, and it describes these nine methods in this run only. LR's variants and controls are left out, and the churn of the variants is in Table 9. Figure 1 plots recovery against churn.

![Figure 1. Post hoc and descriptive. Mean per-seed recovery rate against mean churn per run at p = 0.30 (final recovery run, 200 seeds, seeds 1500 to 1699). The horizontal axis is logarithmic and adds 0.1 so that the four baselines, which move no one, can be shown.](figures/fig3_recovery_vs_churn.png)

Table 7. Post hoc and descriptive. Recovery against disruption at p = 0.30 (final recovery run, 200 generated seeds, seeds 1500 to 1699). The last column is the Pareto comparison described in the text.

| Method | Defined seeds | Mean per-seed recovery rate | Restored of lost games (pooled) | Mean churn per run | Churn per restored game | Mean runtime (s) | Maximum runtime (s) | Non-dominated? |
|---|---|---|---|---|---|---|---|---|
| B1 | 177 of 200 | 0.226 | 90 of 388 | 0.00 | 0.00 | 0.042 | 0.066 | Dominated by B2 |
| B2 | 187 of 200 | 0.254 | 101 of 407 | 0.00 | 0.00 | 0.041 | 0.061 | Yes |
| B3 | 179 of 200 | 0.206 | 83 of 385 | 0.00 | 0.00 | 0.045 | 0.078 | Dominated by B1, B2 |
| B4 | 188 of 200 | 0.196 | 90 of 446 | 0.00 | 0.00 | 0.040 | 0.061 | Yes |
| LR | 193 of 200 | 0.477 | 350 of 680 | 0.96 | 0.55 | 0.053 | 0.100 | Yes |
| SG | 181 of 200 | 0.537 | 329 of 572 | 2.06 | 1.26 | 0.034 | 0.074 | Yes |
| LQ-Greedy | 190 of 200 | 0.617 | 528 of 841 | 2.31 | 0.87 | 0.128 | 0.175 | Yes |
| Rolling | 190 of 200 | 0.547 | 263 of 476 | 33.09 | 25.17 | 0.552 | 8.841 | Dominated by LQ-Greedy |
| Global-CP | 149 of 200 | 0.095 | 35 of 298 | 38.90 | 222.26 | 3.747 | 282.032 | Dominated by B1, B2, B3, B4, LR, SG, LQ-Greedy, Rolling |

No method in Table 7 has a higher mean per-seed recovery rate than LR while moving fewer already-assigned players. The four baselines move no one, and their mean per-seed recovery rates are 0.196 to 0.254. Every method with a higher rate than LR, namely SG, LQ-Greedy and Rolling, moves more players. LR's own variants LR-NER and LR-BLR restore the same 350 games as LR with a churn of 0.95 against 0.96 (Tables 4 and 9), so the statement is about the methods in Table 7. Per restored game, the three variants of LR move 0.535 to 0.543 already-assigned players, against 0.55 for LR. Of the methods that repair, LR moves the fewest players per restored game in this run, though not in every robustness setting (Section 7.7): 0.55, against 0.87 for LQ-Greedy, 1.26 for SG, 25.17 for Rolling and 222.26 for Global-CP. LQ-Greedy moves about 1.6 times as many already-assigned players as LR for each game it restores, and per run LR moves 58 percent fewer already-assigned players than LQ-Greedy. Rolling and Global-CP are not on the trade-off frontier of the run: LQ-Greedy has a higher mean per-seed recovery rate than either, moves fewer players and has a lower mean runtime.

Table A5 tests the churn difference between LR and each competitor. These tests were not part of any family fixed before the run. We added them after seeing the results, so they are post hoc supporting evidence and not a confirmatory claim. They use the same paired Wilcoxon test, BCa settings and Holm correction over three tests as the families fixed before the run. LR moves fewer already-assigned players than each competitor. Against LQ-Greedy the difference is not uniform: LR moves fewer players on 92 seeds, the same number on 68 and more on 40. Against Global-CP and Rolling, LR moves fewer players on all 200 seeds.

At p = 0.20 the pattern is the same in the descriptive values, and nothing there is tested. LR has a churn of 0.83 per run, against 1.54 for LQ-Greedy, 29.36 for Rolling and 33.22 for Global-CP (Table 9).

Five methods are non-dominated (Table 7): B2, B4, LR, SG and LQ-Greedy. Rolling is dominated by LQ-Greedy, and Global-CP by each of the other eight methods. B1 is dominated by B2, and B3 by B1 and B2. A non-dominated method is not a best method. The five trade the three measures against each other, and none of them is best on all three. The four baselines move no already-assigned player, and they recover little (0.196 to 0.254). Among the methods that repair, LR has the lowest churn (0.96 per run), LQ-Greedy has the highest mean per-seed recovery rate (0.617, with a churn of 2.31), and SG lies between the two on both measures. Which of them a user prefers depends on how much moving a player costs compared with losing a game, and we did not measure that.

The status of B4 rests on a runtime difference of a fraction of a millisecond. B4 is non-dominated only because its mean runtime (0.040 s) is lower than B2's (0.041 s). Over the 200 paired seeds the mean difference is 0.4 milliseconds, and the standard deviation of the per-seed differences is 1.5 milliseconds, on one machine. If runtime is ignored, B2 dominates B4, and the non-dominated methods are B2, LR, SG and LQ-Greedy. Every other relation in Table 7 also holds when runtime is ignored, and we draw no conclusion from runtime differences of a few milliseconds. The Global-CP recovery rate rests on 149 defined seeds, below the reliability threshold of 168, but Global-CP also has the highest mean churn and the highest mean runtime of the nine methods, so it is dominated even when its recovery rate is left out.

At p = 0.20 the same comparison is exploratory, because no method reaches the reliability threshold there. The non-dominated methods are again B2, B4, LR, SG and LQ-Greedy. Rolling is dominated by SG and LQ-Greedy, B1 by B4, B3 by B2, and Global-CP by each of the other eight methods. If runtime is ignored, the non-dominated methods at p = 0.20 are B2, LR and LQ-Greedy.

Across all 14 methods at p = 0.30, LR-BLR dominates LR by the strict definition. The two have the same mean per-seed recovery rate (0.477) and the same number of restored games (350 of 680 lost games). LR-BLR has the lower churn (0.95 against 0.96 per run) and the lower mean runtime (0.052 s against 0.053 s, a difference of 1.7 milliseconds). The same holds at p = 0.20, with a churn of 0.82 against 0.83 and a runtime difference of 0.4 milliseconds. No other method dominates LR at either probability. LR-BLR and LR differ only in how a replacement is chosen (Section 4.7). At p = 0.30 the standard deviation of the per-seed runtime differences is 5.7 milliseconds, and LR-BLR is faster on 111 of the 200 seeds, so we do not read this as evidence that one choice rule is better. We keep LR as the method of this paper, and its variants are reported in Tables 4 and 9.

Donor moves and incomplete repairs. LR keeps a donor move when the target game is still below its minimum afterwards. We counted these moves in the replay of Section 4.5, which is a post hoc analysis. At p = 0.30 LR made 120 donor moves. In 86 of them the target was still short at the end of the event, and in none of these 86 was the target formed at its kickoff. Including games that reached the minimum and fell below it again, 99 of the 120 moves went into a game that was not formed. The moves can also cost the donor game. In 10 donor games that were not formed, the final roster plus the players moved out to games that were not formed would have reached the minimum. This is a count on the final rosters, not a run without the moves. At p = 0.20 the figures are 109 moves, 84 still short with none formed later, 89 into games that were not formed and 13 donor games.

The handler keeps the partial roster because a later arrival could complete it. In this run that did not happen for any game that was still short after receiving a donor. These moves are counted in every churn figure of this paper, so the disruption reported for LR is a full count. At p = 0.30 they are 86 of its 193 changed players. Making only the cancellation step all or nothing would not remove them. LR-BLR does that and restores the same 350 games, yet it still makes 83 such moves, on later arrivals, because it shares LR's arrival step. Undoing such moves in both steps is a natural extension. We did not test it, because it changes LR and a fair test needs new seeds.

### 7.4 Runtime

In the runtime family (Table 8), each pair meets the rule fixed before the run: the mean paired difference is negative, the Holm p-value is 4.3 × 10⁻³⁴ for all three pairs, and both methods have 200 raw rows with 200 non-missing runtime values. LR is faster end to end than LQ-Greedy, Global-CP and Rolling on all 200 paired seeds, and its mean runtime is the lowest of the four. Its mean runtime is 2.4 to 70 times lower than the mean runtimes of the three competitors (Table 7). It also has the lowest maximum runtime of the four. Its slowest replication took 0.100 seconds, against 0.175 for LQ-Greedy, 8.841 for Rolling and 282.032 for Global-CP, and none of its 400 replications at the two probabilities failed or timed out, while one Global-CP replication timed out.

Table 8. Confirmatory. Runtime family at p = 0.30: LR minus each competitor in end-to-end runtime. Holm correction over three tests. A negative difference means LR is faster. Seeds 1500 to 1699.

| Comparison | Paired seeds | Mean difference in runtime (s) | 95% BCa interval | Holm p | Wins/ties/losses (LR faster = loss) | Mean runtime of the competitor (s) | Maximum runtime of the competitor (s) |
|---|---|---|---|---|---|---|---|
| LR vs LQ-Greedy | 200 | -0.0751 | (-0.0770, -0.0734) | 4.3 × 10⁻³⁴ | 0/0/200 | 0.128 | 0.175 |
| LR vs Global-CP | 200 | -3.6937 | (-10.0530, -1.1204) | 4.3 × 10⁻³⁴ | 0/0/200 | 3.747 | 282.032 |
| LR vs Rolling | 200 | -0.4984 | (-0.6718, -0.4304) | 4.3 × 10⁻³⁴ | 0/0/200 | 0.552 | 8.841 |
| LR alone | 200 | | | | | 0.053 | 0.100 |

These times are end-to-end runtimes of a replication on one simulator and one machine, not production latency. LR is faster than the three competitors, but it recovers less than LQ-Greedy and Rolling, so faster does not mean better. LR is also not the fastest method in the run: SG, which uses the same handler from its own start, has a mean runtime of 0.034 seconds, and the four baselines have mean runtimes of 0.040 to 0.045 seconds (Table 7). The runtime family compares LR only with the three competitors. Global-CP's mean is driven by a few slow replications, since its median is 0.125 seconds and its maximum is 282.032 seconds. The final runs measure runtime at one size only. Section 7.7 and Figure 2 give runtime at five sizes in the robustness runs, and they support no statement beyond those sizes and this machine.

### 7.5 Reliability threshold and p = 0.20

At p = 0.20 no method meets the threshold of 168 defined seeds. LR has 166, and so do its two controls and its three variants. The four baselines have 133, 132, 132 and 157, SG has 140, LQ-Greedy has 163, Rolling has 162, and Global-CP has 116 on 199 raw rows. LR has a mean per-seed recovery rate of 0.480 and a pooled recovery rate of 0.514 (205 of 399 lost games). The four baselines have mean per-seed recovery rates of 0.283, 0.344, 0.308 and 0.304. Nothing at p = 0.20 is a confirmatory claim. In the robustness runs, on 200 other seeds, LR has 169 defined seeds at p = 0.20, but five of the eight methods have fewer than 168, so the p = 0.20 repair comparison is not assessable there either (Section 7.7).

At p = 0.20, LR is higher than each baseline and every Holm p-value is below 0.001 (Table A6), but because the threshold is not met these comparisons are exploratory and not confirmatory. At p = 0.20, LQ-Greedy has a mean per-seed recovery rate of 0.687 on 163 seeds, Rolling has 0.571 on 162, and Global-CP has 0.165 on 116 seeds. We tested none of these pairs at p = 0.20.

### 7.6 The six recovery measures

Six further measures describe each recovery, and not all of them use the definition of a restored game in Section 7. Viability at kickoff is the share of the games affected by a loss that are formed at their kickoff. It counts each affected game once, even if the game was lost twice, so it differs from the recovery rate, which counts each loss. Back at minimum within the event is the share of lost games whose roster is at or above the minimum at the end of the cancellation event that caused the loss. Such a game can fall below its minimum again before kickoff, so these games are not a subset of the restored games. Minutes to a later repair is the mean time from the cancellation to the first later event after which the game was at its minimum, over restored games that were not back at their minimum within their own event. Kickoff minutes left is the mean time between that event and the kickoff, over restored games. Displaced per recovery is the mean number of players moved out of other games in a cancellation event after which at least one lost game was back at its minimum. Handler time is the time of one event on one machine. A game that is back at its minimum within the event takes zero minutes of simulated time, which is not zero computational latency. Table 9 gives the measures for LR, SG, the three variants of LR and the three competitors at both probabilities, with churn and recruits per run. Each value is a mean over the seeds where it is defined. Rolling is almost never back at its minimum within the event (0.005 at p = 0.30), and Global-CP and Rolling move far more players than LR. LR-NER and LR-GR have zero displacement by construction, because they use only case (a) candidates, which leave nothing. The within-event and viable-at-kickoff shares of Global-CP differ (0.110 and 0.095 at p = 0.30) because of these definitions: the first counts each lost game at the end of its own cancellation event, and the second counts each affected game once, at its kickoff.

Table 9. Descriptive. Recovery measures in the final run. Means over defined seeds.

| p | Method | Viable at kickoff (post-cancellation formation rate) | Back at minimum within the event | Minutes to later repair | Kickoff minutes left | Displaced per recovery | Handler seconds per event (mean of run means) | Churn per run | Recruits per run |
|---|---|---|---|---|---|---|---|---|---|
| 0.30 | LR | 0.454 | 0.442 | 2083.6 | 1532.3 | 0.095 | 3.31 × 10⁻⁵ | 0.96 | 7.78 |
| 0.30 | SG | 0.526 | 0.517 | 1828.7 | 1532.8 | 0.086 | 1.98 × 10⁻⁵ | 2.06 | 21.00 |
| 0.30 | LR-NER | 0.453 | 0.411 | 1689.6 | 1488.7 | 0.000 | 3.45 × 10⁻⁵ | 0.95 | 7.75 |
| 0.30 | LR-GR | 0.453 | 0.409 | 1689.6 | 1508.3 | 0.000 | 3.20 × 10⁻⁵ | 0.93 | 7.78 |
| 0.30 | LR-BLR | 0.454 | 0.442 | 2083.6 | 1532.3 | 0.095 | 3.22 × 10⁻⁵ | 0.95 | 7.78 |
| 0.30 | LQ-Greedy | 0.605 | 0.639 | 1589.5 | 1959.4 | 0.545 | 3.85 × 10⁻⁴ | 2.31 | 7.18 |
| 0.30 | Global-CP | 0.095 | 0.110 | 3537.7 | 3404.9 | 8.468 | 1.85 × 10⁻² | 38.90 | 11.26 |
| 0.30 | Rolling | 0.548 | 0.005 | 2607.0 | 82.6 | 0.333 | 2.33 × 10⁻³ | 33.09 | 10.36 |
| 0.20 | LR | 0.474 | 0.347 | 2638.5 | 1435.5 | 0.148 | 3.45 × 10⁻⁵ | 0.83 | 6.68 |
| 0.20 | SG | 0.570 | 0.449 | 2289.6 | 1569.4 | 0.114 | 2.12 × 10⁻⁵ | 2.04 | 20.52 |
| 0.20 | LR-NER | 0.474 | 0.302 | 2201.0 | 1428.9 | 0.000 | 3.44 × 10⁻⁵ | 0.83 | 6.67 |
| 0.20 | LR-GR | 0.474 | 0.303 | 2201.0 | 1425.6 | 0.000 | 3.49 × 10⁻⁵ | 0.82 | 6.68 |
| 0.20 | LR-BLR | 0.474 | 0.347 | 2638.5 | 1435.5 | 0.148 | 3.45 × 10⁻⁵ | 0.82 | 6.68 |
| 0.20 | LQ-Greedy | 0.675 | 0.646 | 2270.7 | 2158.7 | 0.662 | 3.65 × 10⁻⁴ | 1.54 | 6.16 |
| 0.20 | Global-CP | 0.161 | 0.172 | 2056.6 | 4169.9 | 16.360 | 7.45 × 10⁻³ | 33.22 | 9.15 |
| 0.20 | Rolling | 0.572 | 0.000 | 2911.8 | 78.2 | undefined | 1.94 × 10⁻³ | 29.36 | 8.69 |

### 7.7 Robustness across settings

Every result in this section is exploratory. The 21 settings of Section 5.6 produced 36,000 replications, 30,000 on seeds 1700 to 1899 and 6,000 on extra seeds, with no failure, timeout or exclusion (Table A9). Table 10 summarizes each setting. Appendix C holds the recovery rates, churn, runtime, changes from the baseline, eligibility networks and extra-seed results. Unless a sentence says otherwise, the values are over the 200 seeds 1700 to 1899.

Table 10. Exploratory. Robustness runs: LR and the reading rules of Section 5.6 in each setting (seeds 1700 to 1899). The repair rule compares LR with B1 to B4, the disruption rule with LQ-Greedy, SG and Rolling, and the runtime rule with LQ-Greedy and Rolling. "Not assessable" means that at least one method of a comparison has fewer than 168 defined seeds of 200. Only LR and SG run in the $\gamma$ settings, so the rules do not apply there.

| Setting | LR defined seeds | LR mean per-seed recovery rate | B1 to B4 (range) | Highest rate | Repair rule | Disruption rule | Runtime rule |
|---|---|---|---|---|---|---|---|
| Baseline | 192 of 200 | 0.479 | 0.248 to 0.301 | LQ-Greedy (0.634) | holds | holds | holds |
| τ = 0.75 | 183 of 200 | 0.366 | 0.183 to 0.228 | LQ-Greedy (0.505) | not assessable | holds | holds |
| τ = 1.0 | 138 of 200 | 0.259 | 0.165 to 0.202 | LQ-Greedy (0.345) | not assessable | holds | holds |
| γ = 0.5 | 192 of 200 | 0.479 | not run | SG (0.571) | not applicable | not applicable | not applicable |
| γ = 1 | 192 of 200 | 0.479 | not run | SG (0.571) | not applicable | not applicable | not applicable |
| γ = 2 | 192 of 200 | 0.479 | not run | SG (0.571) | not applicable | not applicable | not applicable |
| p = 0.10 | 108 of 200 | 0.524 | 0.431 to 0.489 | LQ-Greedy (0.730) | not assessable | holds, except vs LQ-Greedy | holds |
| p = 0.20 | 169 of 200 | 0.491 | 0.340 to 0.382 | LQ-Greedy (0.681) | not assessable | holds | holds |
| p = 0.40 | 198 of 200 | 0.453 | 0.184 to 0.226 | LQ-Greedy (0.570) | holds | holds | holds |
| p = 0.50 | 200 of 200 | 0.392 | 0.125 to 0.161 | LQ-Greedy (0.490) | holds | holds | holds |
| 250 × 5 | 81 of 200 | 0.334 | 0.243 to 0.267 | LQ-Greedy (0.416) | not assessable | holds | holds |
| 250 × 10 | 134 of 200 | 0.280 | 0.230 to 0.257 | LQ-Greedy (0.372) | not assessable | holds | holds |
| 1,000 × 10 | 198 of 200 | 0.793 | 0.242 to 0.283 | LQ-Greedy (0.875) | holds | holds | holds |
| 1,000 × 20 | 200 of 200 | 0.701 | 0.197 to 0.245 | LQ-Greedy (0.803) | holds | holds | holds |
| 2,000 × 40 | 200 of 200 | 0.795 | 0.149 to 0.190 | Rolling (0.901) | holds | holds, except vs LQ-Greedy | holds |
| Uniform placement | 194 of 200 | 0.495 | 0.263 to 0.301 | LQ-Greedy (0.641) | holds | holds | holds |
| Near-field placement | 194 of 200 | 0.469 | 0.263 to 0.301 | LQ-Greedy (0.626) | holds | holds | holds |
| Peak-hour arrivals | 193 of 200 | 0.845 | 0.840 to 0.880 | LQ-Greedy (0.920) | does not hold | holds | holds |
| Bursty arrivals | 193 of 200 | 0.406 | 0.119 to 0.159 | LQ-Greedy (0.565) | holds | holds, except vs SG | holds |
| Near-kickoff cancellations | 200 of 200 | 0.388 | 0.023 to 0.036 | LQ-Greedy (0.514) | holds | holds | holds |
| Correlated cancellations | 200 of 200 | 0.198 | 0.068 to 0.089 | LQ-Greedy (0.234) | holds | holds | holds |

On the new seeds LR has a mean per-seed recovery rate of 0.479 on 192 defined seeds, against 0.477 in the final recovery run (Table 4). Its churn per restored game is 0.49, against 0.55, and its mean runtime is 0.072 seconds, against 0.053. The seeds differ, and we did not test these differences. LQ-Greedy has the highest rate (0.634), followed by SG (0.571), Rolling (0.565) and LR, and the baselines have 0.248 to 0.301 (Table C1). SG is above Rolling here, while Rolling was above SG in the final run.

The repair rule holds in 11 of the 18 settings that run all eight methods, does not hold in one and cannot be assessed in six (Table 10), so it holds in 11 of the 12 settings where it can be assessed. It holds at the baseline, at p = 0.40 and 0.50, at the three sizes from 1,000 players up, under both placements, with bursty arrivals and under both cancellation patterns. It does not hold under peak-hour arrivals. There every method restores most of its lost games, with mean per-seed recovery rates of 0.840 to 0.920, and LR (0.845) is below B1, B2 and B3. Its differences from the four baselines range from -0.029 to +0.013, and every interval includes zero, although all four comparisons are reliable comparisons. In six settings, $\tau = 0.75$, $\tau = 1$, p = 0.10, p = 0.20, 250 × 5 and 250 × 10, at least one method of each comparison has fewer than 168 defined seeds, so the rule cannot be assessed. LR's mean per-seed recovery rate is above every baseline's in these six settings as well, and those differences are descriptive (Table C1). Forty combinations of a setting and a method have fewer than 168 defined seeds, all in these six settings, and the lowest count is 68 of 200 (B3 at p = 0.10). No replication failed or timed out, so every shortfall comes from seeds without a lost game. LR loses at least one game on 0.540 of the seeds at p = 0.10 and on 0.405 at 250 × 5, against 0.960 at the baseline.

On all seeds of the five settings with extra seeds, every method reaches 168 defined seeds (Table C6). Under that weaker rule the repair rule holds at $\tau = 0.75$, $\tau = 1$, p = 0.20 and under uniform placement. It does not hold at 250 × 10, where LR's differences from the baselines are +0.008 to +0.036 and no Holm p-value is below 0.05. These results are exploratory and do not change the labels on the 200 seeds. At p = 0.10 and 250 × 5 the threshold was out of reach, and these settings have no extra seeds.

LQ-Greedy has a higher mean per-seed recovery rate than LR in all 18 settings, and the interval of the difference excludes zero in each. Rolling is above LR with an interval that excludes zero in 12 settings, and the order is not determined in four. It changes in two. With near-kickoff cancellations LR has 0.388 against 0.239 for Rolling (difference +0.142, interval 0.101 to 0.185), and with correlated cancellations 0.198 against 0.173 (+0.026, interval 0.003 to 0.050). At 2,000 × 40, Rolling has the highest rate of all methods (0.901). SG is above LR with an interval that excludes zero in 13 settings, and the order is not determined in the other five.

LR has the lowest churn per restored game of the four methods that repair in 16 of the 18 settings (Table C2), and the disruption rule holds in 51 of the 54 comparisons. At p = 0.10, LQ-Greedy moves 1.36 already-assigned players per restored game against 1.88 for LR, and the interval of the difference in churn per run includes zero. At 2,000 × 40, LR moves fewer players per run than LQ-Greedy (19.77 against 24.95) but more per restored game (0.73 against 0.71). With bursty arrivals LR moves fewer players per restored game than SG (0.45 against 0.58), but the interval of the difference in churn per run includes zero. The statement of Section 7.3 that LR moves the fewest players per restored game therefore holds in most settings, not in all.

The runtime rule holds in all 36 comparisons: in every setting LR's mean runtime is below that of LQ-Greedy and of Rolling, with intervals below zero. SG and the four baselines have lower mean runtimes than LR in every setting (Table C3), as in Section 7.4. LR's mean runtime per replication grows from 0.017 seconds at 250 × 5 to 0.967 seconds at 2,000 × 40, and its slowest replication took 1.916 seconds (Figure 2). LQ-Greedy's mean grows from 0.037 to 2.544 seconds, with a slowest replication of 6.520 seconds. Rolling's mean grows from 0.094 to 55.104 seconds, and its slowest replication took 203.679 seconds. Six Rolling replications at 2,000 × 40 took more than 150 seconds, below that setting's limit of 900 seconds. Of Rolling's 433,800 solves in the 18 settings, 552 ended FEASIBLE, 448 of them at 2,000 × 40, and none failed (Table A9). At 1,000 players and more, LR's mean per-seed recovery rate is 0.701 to 0.795 against 0.149 to 0.283 for the baselines, and at 250 players it is 0.334 and 0.280. The size settings change more than size. The number of fields grows with the number of games, and because the arrival rate is fixed, arriving players per initial player fall from 0.195 at 250 × 10 to 0.028 at 2,000 × 40 (Table C5). These runs therefore do not isolate an effect of size, and five sizes on one machine show no growth rate.

![Figure 2. Descriptive. Mean and maximum runtime per replication by size for LR, LQ-Greedy and Rolling in the robustness runs (seeds 1700 to 1899), log scale. The 500 × 10 point is the baseline setting. Times are end-to-end runtimes on one machine.](figures/fig_s10_runtime.png)

As p rises from 0.10 to 0.50, the baselines' mean per-seed recovery rates fall from between 0.431 and 0.489 to between 0.125 and 0.161, and LR's falls from 0.524 to 0.392 (Table C1). LR's change from the baseline setting has an interval that includes zero at p = 0.10, 0.20 and 0.40, and it is -0.088 (interval -0.140 to -0.034) at p = 0.50 (Table C4). LR's churn per run is 0.77 at p = 0.10 and 0.20 and 1.12 and 1.10 at p = 0.40 and 0.50, against 0.92 at the baseline (Table C2). The repair rule holds at p = 0.40 and 0.50. At the two lower values it cannot be assessed, because fewer seeds have a lost game.

At $\tau = 0.75$ and $\tau = 1$ the instances have fewer eligible edges (90.5 and 61.7 against 118.4, Table C5), fewer games form at the start (LR's formation rate at time zero falls by 0.145 and 0.330, Table C4), and every method has a lower mean per-seed recovery rate. LR's mean per-seed recovery rate is 0.366 and 0.259, against 0.479 at $\tau = 0.5$, and its difference from B1 shrinks from 0.203 at the baseline to 0.155 and 0.077. LQ-Greedy has the highest rate at all three values. LR stays above each baseline and below LQ-Greedy and Rolling with intervals that exclude zero, as at the baseline, and the order of LR and SG is not determined at either stricter value.

Uniform and near-field placement leave the eligibility network almost unchanged. The mean number of eligible edges is 118.4 in all three placements, and the paired differences from the baseline are -0.065 (interval -0.135 to -0.015) for uniform placement and -0.005 (interval -0.035 to 0.025) near the fields (Table C5). At the 10-mile radius almost every pair that meets the time threshold is within reach: distance alone excludes 0.02 to 0.08 percent of those pairs. Placement does move players. The mean distance from a player to the nearest field is 1.54 miles at the baseline, 1.62 under uniform placement and 0.56 near the fields. It changes edge costs and the order of candidates, but almost never which players are eligible, so these settings do not test a denser or sparser supply of replacement players. LR's mean per-seed recovery rate is 0.495 and 0.469, its changes from the baseline have intervals that include zero (Table C4), and all three rules hold in both settings.

Peak-hour arrivals keep the average number of arrivals (49.4, as at the baseline), and bursty arrivals give 47.0, because arrivals after the last kickoff are dropped (Table C5). Under peak-hour arrivals every method has a far higher mean per-seed recovery rate, and LR's rises by 0.366 (interval 0.316 to 0.418) to 0.845 (Table C4), but the baselines rise further and the repair rule does not hold. Under bursty arrivals the baselines fall to 0.119 to 0.159 and LR to 0.406, and the repair rule holds. With near-kickoff cancellations the baselines restore almost no lost games (0.023 to 0.036), while LR has 0.388. With correlated cancellations the shocks add 20.0 cancellations per seed on average (184.4 drawn against 164.4), and the rates are lower for every method: 0.198 for LR, 0.234 for LQ-Greedy and 0.068 to 0.089 for the baselines. When cancellations are concentrated, LR keeps its advantage over the baselines. When arrivals are concentrated before the kickoffs, it does not.

In the three $\gamma$ settings every output of LR and SG other than runtime equals the baseline setting on every seed (Table C4), and none of the 16,989 repair choices there differs from the choice at $\gamma = 0$ (Table A7). LR's mean runtime is 0.055 to 0.056 seconds in these settings, against 0.072 seconds at the baseline, although the computation differs only in $\gamma$. Runtime differences of this size between settings therefore do not measure a change in the method's work, and we compare runtimes only within a setting.

## 8. Exact-solver grid

The exact grid compares B5 with B3-repair and SG at five sizes on seeds 1400 to 1499, with 100 seeds per size and one timed B5 solve per seed. A size is kept only if at least 90 of its 100 seeds are solved to optimality. B5 reports OPTIMAL on 100 of 100 seeds at every size, so all five sizes are kept (Table 11).

Table 11. Descriptive. Final exact grid: solver status and mean formation rate. Seeds 1400 to 1499.

| Size (players × games) | B5 solves reported OPTIMAL | Size kept | B5 formation rate | B3-repair formation rate | SG formation rate |
|---|---|---|---|---|---|
| 50 × 5 | 100 of 100 | kept | 0.000 | 0.000 | 0.000 |
| 100 × 10 | 100 of 100 | kept | 0.000 | 0.000 | 0.000 |
| 200 × 20 | 100 of 100 | kept | 0.066 | 0.064 | 0.033 |
| 250 × 25 | 100 of 100 | kept | 0.136 | 0.129 | 0.066 |
| 300 × 30 | 100 of 100 | kept | 0.190 | 0.182 | 0.087 |

At 50 × 5 and 100 × 10 no game forms in the B5 solution on any seed, so the formation gap is undefined on every seed. The formation gap on a seed is the number of games B5 forms minus the number of games the method forms, divided by the number B5 forms. It is defined only on seeds where B5 forms at least one game. A zero gap means the method formed as many games as the exact solver on that seed. Table 12 gives the gap distributions. The zero-gap shares are derived values, and each is shown with its numerator and denominator over the seeds where the gap is defined. The quality gap is the shortfall in total assignment quality against B5, as a share of B5's quality. It is defined only on the seeds where the method forms as many games as B5, so it describes a different set of seeds at each size.

Table 12. Descriptive. Formation gap against B5 in the final exact grid. Seeds 1400 to 1499.

| Size | Method | Seeds with a defined formation gap | Mean formation gap | Seeds with zero gap (derived) | Largest gap | Mean quality gap at equal formation |
|---|---|---|---|---|---|---|
| 50 × 5 | B3-repair | 0 of 100 | undefined | undefined | undefined | undefined |
| 50 × 5 | SG | 0 of 100 | undefined | undefined | undefined | undefined |
| 100 × 10 | B3-repair | 0 of 100 | undefined | undefined | undefined | undefined |
| 100 × 10 | SG | 0 of 100 | undefined | undefined | undefined | undefined |
| 200 × 20 | B3-repair | 74 of 100 | 0.017 | 71 of 74 = 0.959 | 0.500 | 0.044 on 71 seeds |
| 200 × 20 | SG | 74 of 100 | 0.492 | 25 of 74 = 0.338 | 1.000 | 0.008 on 25 seeds |
| 250 × 25 | B3-repair | 100 of 100 | 0.049 | 84 of 100 = 0.840 | 0.500 | 0.072 on 84 seeds |
| 250 × 25 | SG | 100 of 100 | 0.523 | 13 of 100 = 0.130 | 1.000 | 0.049 on 13 seeds |
| 300 × 30 | B3-repair | 100 of 100 | 0.038 | 77 of 100 = 0.770 | 0.286 | 0.077 on 77 seeds |
| 300 × 30 | SG | 100 of 100 | 0.557 | 2 of 100 = 0.020 | 1.000 | 0.019 on 2 seeds |

B3-repair has a zero formation gap on 71 of 74 seeds at 200 × 20 (0.959), on 84 of 100 at 250 × 25 (0.840) and on 77 of 100 at 300 × 30 (0.770). That leaves 3, 16 and 23 seeds with a positive gap. At 300 × 30 the largest gap is 0.286. When B3-repair matches B5 on the number of games, its total quality is still below B5's, by 0.044 on 71 seeds at 200 × 20, 0.072 on 84 seeds at 250 × 25 and 0.077 on 77 seeds at 300 × 30. We do not call B3-repair near-optimal. A mean gap cannot support that label, B3-repair misses the optimum on 16 of 100 seeds at 250 × 25 and 23 of 100 at 300 × 30, and at 50 × 5 and 100 × 10 the gap is undefined. SG has a zero gap on 25 of 74 seeds at 200 × 20, 13 of 100 at 250 × 25 and 2 of 100 at 300 × 30.

B3-repair starts from the greedy B3 assignment. It then takes each game that is below its minimum, starting with the smallest remaining shortfall, and moves players into it, cheapest edge first. A player can come from no game, from another game that is below its minimum, or from a formed game that has players above its minimum. The moves into a game are kept only if the game reaches its minimum. The step has no swap move, in which two players exchange games, and it comes with no optimality guarantee.

B3-repair forms fewer games than B5 on 3 of the 74 seeds with a defined gap at 200 × 20, on 16 of 100 at 250 × 25 and on 23 of 100 at 300 × 30. It forms more games than B5 on no seed. Table A8 in Appendix A.6 lists the 42 seeds. On most of them it forms one game fewer: 3 of 3, 15 of 16 and 22 of 23. On one seed at 250 × 25 (seed 1487, where B5 forms 5 games and B3-repair 3) and one at 300 × 30 (seed 1419, 7 and 5) it forms two fewer. It forms as many games as B5 on every seed where B5 forms exactly one game (32 seeds at 200 × 20, 11 at 250 × 25 and 2 at 300 × 30). On average, the seeds with a positive gap are seeds where B5 forms more games. B5 forms 2.67, 3.88 and 6.43 games on the positive-gap seeds at the three sizes, against 1.75, 3.30 and 5.47 on the seeds where B3-repair matches B5. At 300 × 30 every positive-gap seed has five or more B5 games. These are observations from 42 seeds. We did not test why the shortfalls occur. A possible reason is that the repair has no swap move, so it cannot rearrange players between two games.

The zero gap of B5 is a reference identity derived from the formed count. The result file leaves the formation gap of B5 blank at every size, so it checks the bookkeeping and does not measure the method.

## 9. Discussion

We compare the methods on two dimensions, recovery and assignment disruption. LR's strength is low disruption. It restores a clearly higher share of lost games than the four baselines (Table 5), it moves the fewest already-assigned players per restored game of the compared methods that repair (Table 7), and it is faster than the three competitors (Table 8). No other method in Table 7 dominates it on recovery, disruption and runtime together. The trade-off has a second end. LQ-Greedy and Rolling restore a higher share of lost games than LR, with significant differences (Table 6), and they move more players and take longer. SG also has a higher rate than LR, in a descriptive comparison (Table A4). It moves more players per restored game and it is faster than LR (Table 7). Rolling and Global-CP are not on the trade-off frontier, because LQ-Greedy recovers more than either while moving fewer players and running faster. The comparison of LR with the baselines combines the start with the repair (Section 7.1), so it shows that repair pays and not that LR's choice rule is the best repair. Our answer to RQ1 and RQ2 is that local repair gives up some recovery and in return keeps most of the assignment unchanged.

The low disruption is plausibly a result of locality. LR repairs only the game that fell below its minimum. It takes a free eligible player, or a player from exactly one overlapping game that stays at or above its minimum, and it leaves every other game alone. LQ-Greedy repeats the B3-repair step over the whole assignment after each event, and it also draws on players in games below their minimum and on surplus players in formed games. That wider search finds more repairs and moves more players. No experiment isolates this explanation. The low disruption does not come from one choice rule, because the three variants of LR move about as many players per restored game as LR does (Section 7.3). It does not come from the churn-penalty weight either, which is zero in every final run and changed no choice where it was positive (Section 3.3).

If restoring the largest share of lost games matters more than moving players, LQ-Greedy is the better choice in our simulation, and it moves far fewer players than Rolling or Global-CP. If moving a player is costly, LR is the better choice (Tables 4 and 7). These are simulation results for the baseline setting and the robustness settings (Sections 5.5 and 7.7), and they do not show which choice a real organizer would prefer.

Across the settings of Section 7.7 the trade-off of the final run mostly held. LR's repair advantage over the baselines held wherever the comparison could be assessed, except under peak-hour arrivals, where every method restored most lost games and LR's differences from the baselines could not be told apart from zero. LQ-Greedy had a higher mean per-seed recovery rate than LR in every setting. LR was faster than LQ-Greedy and Rolling in every setting, and it moved the fewest players per restored game in most settings but not in all. Rolling's rate fell below LR's when cancellations came close to kickoff or in groups. These results are exploratory, and the experiments do not show why a rule fails where it fails. The size settings also change the supply of arriving players, and at a 10-mile radius the placement settings barely change who is eligible, so neither isolates the factor its name suggests.

Assignment disruption may matter for a pickup-game app. A player who joined the 6 pm game may have planned around it, arranged travel to that field or be playing with friends, and a player who is moved often might stop trusting the schedule. These costs are possible, we did not measure them, and different moves can cost players different amounts. Player preferences are future work. LR's runtimes are short at every tested size (Sections 7.4 and 7.7), so a repair could run on every cancellation as it happens. We did not observe how real players respond to being moved.

Operating local repair in a coordination platform is planned use and not a result, and the study did not test it. Each cancellation or arrival is one event, and the handler changes only the games that event affects. A cancellation removes the player from every game that has not kicked off, and the handler repairs each of those games that fell below its minimum (Section 4.4). An event can add replacement players to the affected game and move already-assigned players out of a donor game, and a platform would have to notify these players. The method does not model notifications or delays, and the simulator applies each event at once. It assumes that every player who is added or moved accepts. A refusal would act like a new cancellation by that player and could start a further repair, which the paper does not measure. The kickoff freeze keeps the repair away from games that have started: the handler changes only games with a kickoff later than the event time, and a donor game must also kick off later, so no player is moved out of or into a game that has started (Section 4.5). Local repair is most useful when moving already-assigned players is costly or unwelcome and when a response must be fast (Table 7 and Section 7.4).

Global-CP restores few of its lost games (Tables 4 and 9). A lower count of lost games is not a better result, because the count depends on how many games a method had formed, and how full they were, before each cancellation. The comparison of LR with Global-CP is not established, because Global-CP has 149 defined seeds, below the reliability threshold of 168 (Section 7.2). The formulation explains the low count. The model counts formed games and does not ask for a particular game to be formed, so a lost game that cannot reach its minimum in the same solve is emptied and its players can be used elsewhere. Global-CP runs no solve on arrivals, and an arriving player is placed by the direct rule of B3, which prefers games that already have players. LR instead keeps the partial roster of a lost game and retries it on later arrivals. A per-game diagnostic on 10 development seeds agrees with this explanation: nearly all of Global-CP's lost games were empty at the end of their own event, and every solve ended OPTIMAL well within its limit (Section 7.2). It is development evidence, and the final run had no per-game check. Time limits are unlikely to explain much, because only a small share of the solves ended FEASIBLE. One Global-CP replication at p = 0.20 timed out (Table A9), and Global-CP's mean runtime is driven by a few slow replications (Section 7.4).

LR starts from B3-repair because that start forms more games and disrupts fewer players. With the same repair handler, the B3-repair start forms more games before any cancellation than the start of SG (Table 2) and moves fewer than half as many already-assigned players (Table 7). SG's recovery rate is higher, although LR restores more games in number, because it also loses more (Table 4). SG starts with fewer formed games and loses fewer, which may explain part of the difference in rate. We did not test this. Both starts have far higher mean per-seed recovery rates than the baselines, so the repair handler works from either start (Table 4). Within LR, repair after arrivals matters more than replacement after cancellations (Table A4). These control comparisons are secondary and uncorrected.

For the static start, B3-repair forms more games than SG at both sizes (Table 3), and a local-search extension of it did not improve it on development seeds (Section 6). It does not always reach the exact solver's number of formed games, and Section 8 and Table A8 show where it falls short. We did not test why SG forms fewer games. One plausible cause is its order of construction. It ranks games by slack, fills them one at a time and releases any game that stays below its minimum before retrying, so a player taken early for one game may be the only eligible player for another.

Minimum-roster hardness in the one-game setting was already known from lower-quota matching, so the reduction is a standard one applied to our formulation and not a new general hardness result. It holds for arbitrary explicit eligibility graphs only, and the two open cases of Section 3.5 are not covered. The exact solver reached optimality on every seed of the final grid, so the gaps reported here are exact for these instances.

## 10. Limitations

All results come from simulation. We did not observe real players, sign-ups (RSVPs), no-shows or cancellations, and the simulator draws arrivals and cancellations from the rules in Section 4.9. No outcome in this paper comes from real participation, RSVP, cancellation or attendance data, and we have not evaluated the algorithm in an operational sports setting. Testing with anonymized real scheduling and participation data is future work.

Initial players live in four population-weighted residential clusters inside San Francisco (Section 5.1), and the pitches are real OpenStreetMap pitches. The robustness runs move the initial players to uniform and near-field placements, but at the 10-mile radius this changes almost no eligible pair, so they do not test a scarcer supply of replacement players. A smaller radius, other cities and other numbers of clusters are untested. Peak-hour and bursty arrivals and two cancellation patterns were each tested in one setting, with arriving players placed as in the baseline. Other patterns, and real ones, are untested. The recovery run has 500 players and 10 games, and the largest exact-grid instance has 300 players and 30 games. The robustness runs add sizes up to 2,000 players and 40 games, but they change the number of fields and of arriving players per initial player together with the size, and five sizes on one machine show no growth rate. Larger instances, and the exact solver at the robustness sizes, are untested.

Distance is straight-line (Haversine), and road distance is longer. On 200 sampled pairs of pitches and block-group centroids, the mean ratio of road distance to straight-line distance is 1.483 (95 percent BCa interval 1.450 to 1.526; median 1.414, interval 1.395 to 1.444). The engine uses Haversine distance, and the model does not check travel time between a player's consecutive games, so our claims apply to assignments in which that travel is not binding. Neither the final runs nor the robustness runs establish effects of real road travel times.

With $\tau = 0.5$ a player whose availability covers only half of a game is eligible for it and, once assigned, counts as a full player toward the minimum and maximum roster for the whole game. A real game may not have its minimum number of players present for its whole length. The value $\tau = 0.5$ is a modeling choice and not derived from player data, and the robustness runs test $\tau = 0.75$ and $\tau = 1$ in one setting each (Section 3.1). How much of a game real players must attend is untested.

The model leaves out player preferences for skill, position, teammates, gender, field quality, weather, cost and transport, and the final runs do not establish effects of preferences or skill. Players do not choose among games, and they do not react to the assignments they receive, so strategic behavior is not modeled. The simulator assumes that a player who stays in a game shows up unless the event stream cancels them. Assignment disruption (algorithmic churn) counts moves made by the algorithm. It does not measure how much a move costs a player or how the player feels about it.

LR keeps a donor move when the target game remains short (Section 7.3).

The recovery rate is defined only on seeds with a lost game. At p = 0.20 no method reaches the reliability threshold, so every p = 0.20 comparison is exploratory (Section 7.5), and at p = 0.30 the Global-CP comparison is blocked for the same reason (Section 7.2). The comparisons with the four baselines combine the start with the repair, because the baselines start from their own assignments. The churn tests of Section 7.3 were added after the results were known. The recovery run as a whole carries the label exploratory, because it contains the p = 0.20 results (Appendix A). The Rolling parameters were chosen on development seeds, and the development runs of the competitors started from a different static assignment than the final runs. Every robustness result is exploratory. Holm correction is applied within each setting only, not across the 21 settings, so some small p-values among them may arise by chance. In six settings at least one method misses the reliability threshold on the 200 seeds, and the analysis on extra seeds uses a weaker rule.

Timings are wall-clock times on one machine and are not a claim about production latency. They also vary between runs of the same computation: in the $\gamma$ settings LR's mean runtime differs from the baseline setting although every other output is equal (Section 7.7), so runtimes are compared only within a setting. The exact benchmark and Global-CP have a 60-second wall-clock limit and a 30-second deterministic limit, with one worker. Each replication has a limit of 300 seconds, and 900 seconds at 2,000 players and 40 games in the robustness runs. One Global-CP replication of the recovery run reached the 300-second limit and is excluded (Table A9). Where no exact game forms, the gaps are undefined.

The hardness result is for arbitrary explicit eligibility graphs. The two open cases of Section 3.5, eligibility from geometry alone and the overlap rule without a minimum roster, are not analyzed, and the paper makes no claim about them. The three-dimensional matching check covers small instances only and is a software test, not a proof (Appendix B). The literature review is not systematic, and its two statements about gaps in the literature describe only the sources we reviewed (Section 2.6).

## 11. Conclusion

We modeled pickup-game formation as a spatiotemporal matching problem with a minimum roster and an overlap rule, and we proposed a local repair procedure (LR). For arbitrary explicit eligibility graphs the minimum-roster problem is NP-hard by a standard reduction, not a new general hardness result, and two cases remain open (Section 3.5).

LR produced no constraint violation in any run. It restored a clearly higher share of lost games than baselines without repair. Of the compared methods that repair, it moved the fewest already-assigned players per restored game, and it was faster than the three recovery competitors. SG, LQ-Greedy and Rolling restored a higher share of lost games with more disruption. Local repair is therefore the choice when disruption matters, and LQ-Greedy when restoring the largest share of lost games matters more. The comparison with Global-CP is not established. In exploratory runs the advantage over the baselines held in most assessable settings, but not under peak-hour arrivals.

All results come from simulation on synthetic data, and real-world validation is future work. A natural next step is to undo donor moves that do not complete a game. Further steps are a road-based travel-time constraint between a player's consecutive games, a design that reaches the reliability threshold at p = 0.20, larger sizes and smaller radii, and anonymized real scheduling and participation data.

## Data and code availability

The code, configurations, seed lists, synthetic data, raw per-seed results, analysis scripts and dependency versions are available at https://github.com/saulopezguisado/pickup-local-repair, and the README gives the command for each results table and figure. The geographic inputs include OpenStreetMap data (© OpenStreetMap contributors, ODbL) and United States Census data.

## References

Akbarpour, M., Li, S., and Oveis Gharan, S. (2020). Thickness and information in dynamic matching markets. Journal of Political Economy, 128(3), 783-815. https://doi.org/10.1086/704761

Anagnostopoulos, A., Becchetti, L., Castillo, C., Gionis, A., and Leonardi, S. (2012). Online team formation in social networks. In Proceedings of the 21st International Conference on World Wide Web (WWW 2012), pp. 839-848. https://doi.org/10.1145/2187836.2187950

Aouad, A., and Sarıtaç, Ö. (2022). Dynamic stochastic matching under limited time. Operations Research, 70(4), 2349-2383. https://doi.org/10.1287/opre.2022.2293

Arulselvan, A., Cseh, Á., Groß, M., Manlove, D. F., and Matuschke, J. (2015). Many-to-one matchings with lower quotas: algorithms and complexity. In Algorithms and Computation, Lecture Notes in Computer Science, pp. 176-187. https://doi.org/10.1007/978-3-662-48971-0_16

Arulselvan, A., Cseh, Á., Groß, M., Manlove, D. F., and Matuschke, J. (2018). Matchings with lower quotas: algorithms and complexity. Algorithmica, 80(1), 185-208. https://doi.org/10.1007/s00453-016-0252-6

Bernstein, A., Holm, J., and Rotenberg, E. (2019). Online bipartite matching with amortized O(log^2 n) replacements. Journal of the ACM, 66(5), pp. 1-23. https://doi.org/10.1145/3344999

Biró, P., Fleiner, T., Irving, R. W., and Manlove, D. F. (2010). The college admissions problem with lower and common quotas. Theoretical Computer Science, 411(34-36), 3136-3153. https://doi.org/10.1016/j.tcs.2010.05.005

Cheng, Y., Yuan, Y., Chen, L., Giraud-Carrier, C., Wang, G., and Li, B. (2021). Event-participant and incremental planning over event-based social networks. IEEE Transactions on Knowledge and Data Engineering, 33(2), 474-488. First published online 2019. https://doi.org/10.1109/TKDE.2019.2931906

Fu, Y., Qi, K., Shi, Y., Shen, Y., Xu, L., and Zhang, X. (2023). Dynamic task assignment framework for mobile crowdsensing with deep reinforcement learning. Wireless Communications and Mobile Computing, 2023, article 7093792, pp. 1-16. https://doi.org/10.1155/2023/7093792

Huang, Y., Liu, Y., Zhou, X., Ren, T., Yang, Z., Li, K., and Li, K. (2026). Optimizing dynamic task assignment in spatial crowdsourcing: bilateral preference-aware approaches. IEEE Transactions on Mobile Computing, 25(2), 1613-1627. https://doi.org/10.1109/TMC.2025.3603833

Lappas, T., Liu, K., and Terzi, E. (2009). Finding a team of experts in social networks. In Proceedings of the 15th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 467-476. https://doi.org/10.1145/1557019.1557074

Li, K., Lu, W., Bhagat, S., Lakshmanan, L. V. S., and Yu, C. (2014). On social event organization. In Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 1206-1215. https://doi.org/10.1145/2623330.2623724

Li, Z., Wang, H., and Yan, Z. (2023). Fully online matching with stochastic arrivals and departures. Proceedings of the AAAI Conference on Artificial Intelligence, 37(10), 12014-12021. https://doi.org/10.1609/aaai.v37i10.26417

Ma, S., Zheng, Y., and Wolfson, O. (2013). T-share: A large-scale dynamic taxi ridesharing service. In 2013 IEEE 29th International Conference on Data Engineering (ICDE), pp. 410-421. https://doi.org/10.1109/icde.2013.6544843

Ortega, J. (2016). Playing tennis without envy. arXiv preprint arXiv:1608.08085, version 1. The arXiv record says forthcoming in Mathematics Today. We found no published version. https://doi.org/10.48550/arXiv.1608.08085

Ramjattan, R., Hosein, N., Hosein, P., and Knoesen, A. (2022). Dynamic group formation in an online social network. Technological Forecasting and Social Change, 176, article 121461. https://doi.org/10.1016/j.techfore.2021.121461

Ropke, S., and Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the pickup and delivery problem with time windows. Transportation Science, 40(4), 455-472. https://doi.org/10.1287/trsc.1050.0135

She, J., Tong, Y., and Chen, L. (2015). Utility-aware social event-participant planning. In Proceedings of the 2015 ACM SIGMOD International Conference on Management of Data, pp. 1629-1643. https://doi.org/10.1145/2723372.2749446

She, J., Tong, Y., Chen, L., and Cao, C. C. (2016). Conflict-aware event-participant arrangement and its variant for online setting. IEEE Transactions on Knowledge and Data Engineering, 28(9), 2281-2295. https://doi.org/10.1109/TKDE.2016.2565468

Wu, Q. (2022). Dynamic matching with teams. Operations Research Letters, 50(5), 618-622. https://doi.org/10.1016/j.orl.2022.09.002

Yokoi, Y. (2017). Envy-free matchings with lower quotas. In 28th International Symposium on Algorithms and Computation (ISAAC 2017), LIPIcs vol. 92, pp. 67:1-67:12. https://doi.org/10.4230/LIPIcs.ISAAC.2017.67

Zhao, Y., Zheng, K., Wang, Z., Deng, L., Yang, B., Pedersen, T. B., Jensen, C. S., and Zhou, X. (2024). Coalition-based task assignment with priority-aware fairness in spatial crowdsourcing. The VLDB Journal, 33(1), 163-184. First published online 2023. https://doi.org/10.1007/s00778-023-00802-3

Zhou, X., Liang, S., Li, K., Gao, Y., and Li, K. (2022). Bilateral preference-aware task assignment in spatial crowdsourcing. In 2022 IEEE 38th International Conference on Data Engineering (ICDE), pp. 1687-1699. https://doi.org/10.1109/ICDE53745.2022.00172

## Appendix A. Evidence labels, deviations and additional results

### A.1 Evidence labels

Each result from the final runs carries one of the five evidence labels of Section 5.3: confirmatory, claim not supported, exploratory, post hoc or descriptive. A confirmatory label means that the result belongs to a pre-set family whose success rule (Section 5.4) was met. Development results come from seeds 1300 to 1329, were used only for method choices and tuning, and are labeled development. The recovery run covers two cancellation probabilities. The p = 0.30 results meet every rule fixed before the run for the primary family. The p = 0.20 results do not, because LR has 166 defined seeds against the required 168, so they are exploratory. Because both come from one run, the run as a whole is recorded as exploratory, and we report the p = 0.30 primary result as a comparison under rules fixed before the run. Every result of the robustness runs (Section 5.6) is exploratory, including a reliable comparison.

### A.2 Deviations from the plan

The deviations from the plan are listed in Table A1. A separate paragraph below covers the robustness runs.

Table A1. Deviations from the plan and their effect on the results.

| No. | Deviation | Effect |
|---|---|---|
| 1 | The tuning of Rolling's H and Delta and the development runs of the competitors started from a local-search extension of B3-repair, which did not improve on B3-repair on the development seeds (Section 6). The final runs start from B3-repair. | Formation rates per seed are identical for the two starts, but the assignments can differ. Development results are not confirmatory. |
| 2 | The first tuning of Rolling used an earlier version of the rule for players who hold a game the solver may not change (a game that has kicked off or lies outside the horizon) and that is below its minimum. That version fixed all of such a player's other assignments, which made the solver model infeasible at 60 events, and every grid point had failed solves. We corrected the rule, kept the eligibility rule and the grid, and repeated the tuning on the same development seeds. The correction also applies to Global-CP. | Development seeds 1300 to 1309 were used twice for tuning. No final seed was affected. |
| 3 | One Global-CP replication at p = 0.20 (seed 1668) timed out at 300 seconds. | It is excluded and not imputed. Global-CP has 199 rows at p = 0.20. |
| 4 | The recovery statistics were computed after the run. The analysis functions were fixed before the run, and only the final method names and pairs were supplied afterwards. | None on the numbers. |
| 5 | Tables 7 and A5, Figure 1 and the start-matched check of Section 7.1 were added after the results were known. They use only result files of the recovery run and the fixed statistics settings. | Supporting evidence, labeled post hoc. No family fixed before the run changed. |
| 6 | After the runs we added missing metadata to some result files so that the automated checks could read them, and we compared the Rolling selection file with its stored hash. In the development runs, the stored code hashes did not cover the competitor code. | None on the numbers. |
| 7 | The donor-move count of Section 7.3, the LR check counts of Section 4.5 and the threshold sensitivity calculation of Section 5.3 were made after the results were known. The counts replay LR on the seeds of the final recovery run with the same code. | None on the numbers. All three are labeled or described as made afterwards. |

Robustness runs. The settings, seeds, threshold, extra-seed rule and reading rules of Section 5.6 were fixed before seeds 1700 to 1899 were run. Two choices were made from development runs, by rules fixed before them. The replication limit at 2,000 players and 40 games was raised from 300 to 900 seconds for every method, because one Rolling replication there took more than 150 seconds on development seeds, and no robustness replication reached either limit. The numbers of extra seeds were set from the development pilot (Section 5.6). We also ran the pilot twice on development seeds, once with the counts of Table A7 and once without, to check that counting changes no result. All 3,960 rows of the methods other than Rolling were identical. One of the 540 Rolling rows differed, on one seed at 2,000 players and 40 games, and its solver trace differed too. Rolling's solves have a wall-clock limit, so its results can depend on machine speed.

### A.3 Secondary and post hoc comparisons

Tables A2 and A3 give the secondary comparisons of the static run (Section 6), Table A4 the secondary comparisons of the recovery run (Section 7.1) and Table A5 the post hoc churn tests (Section 7.3).

Table A2. Descriptive, with uncorrected p-values. Secondary comparisons in formation rate. Mean difference is B3-repair minus the named method. Seeds 1400 to 1499.

| Size | Comparison | Mean difference in formation rate | Uncorrected p | Wins/ties/losses |
|---|---|---|---|---|
| 500 × 10 | B3-repair vs B1 | +0.0550 | 9.6 × 10⁻¹¹ | 47/53/0 |
| 500 × 10 | B3-repair vs B2 | +0.0450 | 1.3 × 10⁻⁸ | 39/60/1 |
| 500 × 10 | B3-repair vs B3 | +0.0640 | 1.1 × 10⁻¹¹ | 53/47/0 |
| 500 × 10 | B3-repair vs B4 | +0.0200 | 4.5 × 10⁻⁵ | 22/76/2 |
| 500 × 10 | B3-repair vs SG | +0.0700 | 1.7 × 10⁻¹¹ | 57/41/2 |
| 250 × 25 | B3-repair vs B1 | +0.0596 | 4.0 × 10⁻¹⁵ | 79/21/0 |
| 250 × 25 | B3-repair vs B2 | +0.0276 | 2.2 × 10⁻⁹ | 47/51/2 |
| 250 × 25 | B3-repair vs B3 | +0.0624 | 2.1 × 10⁻¹⁵ | 81/19/0 |
| 250 × 25 | B3-repair vs B4 | +0.0064 | 0.017 | 21/71/8 |
| 250 × 25 | B3-repair vs SG | +0.0632 | 1.4 × 10⁻¹⁵ | 82/18/0 |

Table A3. Descriptive, with uncorrected p-values. B3-repair minus SG in other metrics. The p-values are not corrected. Seeds 1400 to 1499.

| Size | Metric | B3-repair minus SG | Uncorrected p | Wins/ties/losses | Paired seeds |
|---|---|---|---|---|---|
| 500 × 10 | Total quality | +4.290 | 2.4 × 10⁻⁸ | 61/10/29 | 100 |
| 500 × 10 | Fill rate | -0.034 | 1.3 × 10⁻¹¹ | 10/17/73 | 100 |
| 500 × 10 | Runtime (s) | +0.000345 | 4.1 × 10⁻¹⁸ | 99/0/1 | 100 |
| 250 × 25 | Total quality | +10.403 | 8.2 × 10⁻¹⁶ | 83/12/5 | 100 |
| 250 × 25 | Fill rate | -0.039 | 1.7 × 10⁻⁸ | 17/17/50 | 84 |
| 250 × 25 | Runtime (s) | +0.000592 | 3.9 × 10⁻¹⁸ | 100/0/0 | 100 |

Table A4. Descriptive, with uncorrected p-values. Secondary comparisons at p = 0.30 in mean per-seed recovery rate. Mean difference is LR minus the named method.

| Comparison | Paired seeds | Mean difference | 95% BCa interval | Uncorrected p | Rank-biserial r (95% CI) | Wins/ties/losses |
|---|---|---|---|---|---|---|
| LR vs LR without replacement after cancellations | 193 | +0.053 | (0.037, 0.078) | 2.5 × 10⁻⁹ | 0.884 (0.671, 0.969) | 54/133/6 |
| LR vs LR without repair after arrivals | 193 | +0.107 | (0.078, 0.145) | 4.9 × 10⁻¹⁰ | 0.955 (0.859, 0.989) | 49/137/7 |
| LR vs SG (its own start) | 180 | -0.045 | (-0.084, -0.009) | 0.019 | -0.305 (-0.530, -0.046) | 28/102/50 |

Table A5. Post hoc. Paired tests of churn per run at p = 0.30: LR minus each competitor. Holm correction over three tests. A negative difference means LR moves fewer players. Seeds 1500 to 1699.

| Comparison | Paired seeds | Mean difference in churn per run | 95% BCa interval | Holm p | Rank-biserial r (95% CI) | LR lower/ties/LR higher |
|---|---|---|---|---|---|---|
| LR vs LQ-Greedy | 200 | -1.34 | (-1.88, -0.91) | 2.7 × 10⁻⁸ | -0.553 (-0.694, -0.384) | 92/68/40 |
| LR vs Global-CP | 200 | -37.93 | (-40.15, -35.88) | 4.2 × 10⁻³⁴ | -1.000 (interval not defined) | 200/0/0 |
| LR vs Rolling | 200 | -32.13 | (-33.78, -30.56) | 4.2 × 10⁻³⁴ | -1.000 (interval not defined) | 200/0/0 |

### A.4 Recovery at p = 0.20

Table A6 gives the exploratory paired comparisons of LR with the four baselines at p = 0.20 that Section 7.5 summarizes.

Table A6. Exploratory. LR minus each baseline at p = 0.20. Holm correction over four tests.

| Comparison | Paired seeds | Mean difference | 95% BCa interval | Holm p | Rank-biserial r (95% CI) | Wins/ties/losses |
|---|---|---|---|---|---|---|
| LR vs B1 | 126 | +0.204 | (0.134, 0.278) | 2.9 × 10⁻⁶ | 0.651 (0.421, 0.813) | 58/54/14 |
| LR vs B2 | 126 | +0.158 | (0.080, 0.235) | 2.0 × 10⁻⁴ | 0.479 (0.233, 0.670) | 55/47/24 |
| LR vs B3 | 132 | +0.236 | (0.162, 0.310) | 1.6 × 10⁻⁷ | 0.731 (0.519, 0.862) | 59/58/15 |
| LR vs B4 | 154 | +0.208 | (0.138, 0.277) | 4.8 × 10⁻⁷ | 0.643 (0.434, 0.786) | 66/67/21 |

### A.5 Verification checks

Table A7 lists the checks of Section 4.5 for the three final runs and for the robustness runs.

Table A7. Descriptive. Verification checks. The final runs are counted separately (recovery, static, exact). The robustness runs cover 30,000 replications on seeds 1700 to 1899, each check runs after every event, a failure would have stopped the run, and the counts are summed over events, so a pair that stays assigned is counted once per event. "Not recorded" means that the run has no counter for that check. A removal is a player other than the canceller who is taken out of a game by a repair step.

| Check | What was checked | Final runs: examined | Final runs: failures | Robustness runs: examined | Robustness runs: failures |
|---|---|---|---|---|---|
| Eligible edge | Every assigned pair is an eligible edge | 5,599 recovery rows; 1,200 static rows; 1,500 exact rows | Recovery 0; static 0; exact 0 | 983,728,854 pairs | 0 |
| Capacity | No game is above its maximum roster | 5,599 recovery rows; 1,200 static rows; 1,500 exact rows | Recovery 0; static 0; exact 0 | 111,251,440 game rosters | 0 |
| Overlap | No player holds two overlapping games | 5,599 recovery rows; 1,200 static rows; 1,500 exact rows | Recovery 0; static 0; exact 0 | 74,023,831 pairs of a player's games | 0 |
| Duplicate assignment | No pair appears twice, and an added pair is not already assigned | 5,599 recovery rows; 1,200 static rows; 1,500 exact rows | Recovery 0; static 0; exact 0 | 461,558 added pairs | 0 |
| Arrival | An added player has arrived by the event time | not recorded | not recorded | 461,558 added pairs | 0 |
| Cancelled player not assigned again | No handler assigns a player it has marked ineligible | Not counted | Not counted; a failure stops the run for the competitors | 425,135 added pairs from the first cancellation on | 0 |
| Kickoff freeze | No event adds or removes a pair on a game that has kicked off | 1,036,434 events (766,989 cancellations, 269,445 arrivals) | 0 added; 0 removed | 1,290,510 added or removed pairs | 0 |
| Donor game kickoff | Every removal comes from a game with a kickoff after the event | 28,946 removals in the recovery run, over all methods | 0 | not recorded | not recorded |
| Donor viability | A game that was still formed after the direct effect of the event stays at or above its minimum after a removal | 3,148 removals from such games; 1,036,434 events for the event-level count | 0 donors left below the minimum; 0 viability failures | 52,302 donor games | 0 |
| Replay of the event stream | Replaying the events from the starting assignment reproduces the final assignment | 5,599 rows; 1,036,434 events | 0 rows with a mismatch; 0 events not consistent | not recorded | not recorded |
| Recovery identity | Restored games equal the recovery rate times the lost games | 4,730 rows checked; 869 rows have no lost game, so the check does not apply | 0 | not recorded | not recorded |
| Donor reconciliation | The per-event donor counts agree with the rows of the donor audit | 1,036,434 event rows | 0 (all 1,036,434 passed) | not recorded | not recorded |
| Per-event checks | After every event: eligible edge, capacity, overlap and no addition after kickoff | Not counted | Not counted; a failure stops the run | counted in the rows above | see above |
| Roster at kickoff | The final roster of each game equals its roster at kickoff | not recorded | not recorded | every game of 30,000 replications | 0 |
| Repair choice at γ = 0 | In the γ settings, the chosen candidate is also first when rescored at γ = 0 | not applicable | not applicable | 16,989 repair choices | 0 differ |
| Multi-game cancellation | Accepted cancellations that remove the player from two or more future games (a count, not a check) | not recorded | not recorded | 41,762 cancellations, 83,949 games | not a check |

The violation counts come from s9r_recovery_raw.csv, s9c_static_raw.csv and s9c_exact_raw.csv. The donor and event checks come from s9r_recovery_donor_audit.csv, s9r_recovery_donor_events.csv, s9r_recovery_identity_checks.csv and s9r_recovery_donor_reconciliation.csv. The robustness counts come from the per-replication counters in the raw files of the robustness run.

### A.6 Seeds where B3-repair forms fewer games than the exact solver

Table A8 lists the seeds of the final exact run on which B3-repair forms fewer games than B5, that is, a positive formation gap (Section 8). B5 reported OPTIMAL on every one of these seeds. Seed numbers are the seed numbers of the run, from the result file s9c_exact_raw.csv.

Table A8. Descriptive. Seeds in the final exact run (seeds 1400 to 1499) with a positive formation gap for B3-repair.

| Size | Seeds with a defined formation gap | Seeds with a positive gap | One game fewer | Two games fewer | Seed numbers |
|---|---|---|---|---|---|
| 200 × 20 | 74 | 3 | 3 | 0 | 1430, 1437, 1438 |
| 250 × 25 | 100 | 16 | 15 | 1 (seed 1487) | 1400, 1410, 1419, 1426, 1431, 1446, 1452, 1459, 1461, 1463, 1467, 1468, 1473, 1487, 1490, 1495 |
| 300 × 30 | 100 | 23 | 22 | 1 (seed 1419) | 1404, 1411, 1415, 1417, 1419, 1425, 1426, 1428, 1429, 1431, 1436, 1442, 1447, 1452, 1454, 1455, 1465, 1466, 1469, 1474, 1475, 1482, 1492 |

### A.7 Failures and excluded replications

Table A9 gives, for each run, the planned replications, the rows written and the failures. A planned replication is one method on one seed at one size or probability. The recovery run has one excluded replication, and no other run has one. The competitors had no failed solves in the recovery run: 0 for Global-CP (2,252 solves at p = 0.30 and 1,561 at p = 0.20), 0 for Rolling (23,366 and 19,648) and 0 for LQ-Greedy, which uses no solver. The 28 and 7 FEASIBLE solves of Global-CP are not failures. The 6,000 replications on extra seeds belong to the five settings of Table C6.

Table A9. Descriptive. Planned replications, rows written, failures and exclusions in the three final runs and the robustness runs.

| Run | Planned replications | Rows written | Failures or exclusions | Detail | Result file |
|---|---|---|---|---|---|
| Final static run | 1,200 (6 methods × 2 sizes × 100 seeds) | 1,200 | 0 failures, 0 timeouts, 0 exclusions | No failure record. All four violation counts are 0. | s9c_static_raw.csv; failures.csv (no records) |
| Final exact run | 1,500 (3 methods × 5 sizes × 100 seeds) | 1,500 | 0 failures, 0 timeouts, 0 exclusions | No failure record. B5 reported OPTIMAL on all 500 solves. All four violation counts are 0. | s9c_exact_raw.csv; failures.csv (no records) |
| Final recovery run | 5,600 (14 methods × 2 probabilities × 200 seeds) | 5,599 | 0 solver failures, 1 timeout, 1 excluded replication | Global-CP, p = 0.20, seed 1668, stopped by the 300-second limit. No row, not imputed. | s9r_recovery_raw.csv; failures.csv; competitor_solver_failed_counts.csv; s9r_recovery_solver_events.csv |
| Robustness run, seeds 1700 to 1899 | 30,000 (18 settings × 8 methods and 3 settings × 2 methods, 200 seeds) | 30,000 | 0 failures, 0 timeouts, 0 exclusions | Rolling: 433,248 solves OPTIMAL, 552 FEASIBLE, 0 failed. 6 Rolling replications at 2,000 × 40 took more than 150 seconds, below the limit of 900. | s10_completeness.csv; s10_failures_table.csv; s10_rolling_solver_status.csv |
| Robustness run, extra seeds | 6,000 (5 settings × 8 methods) | 6,000 | 0 failures, 0 timeouts, 0 exclusions | No failure record. | s10_completeness.csv; s10_failures_table.csv; s10_rolling_solver_status.csv |

## Appendix B. Software check of the three-dimensional matching reduction

The reduction in Section 3.5 is checked in software on small instances. For each instance the check compares two answers: a brute-force search for a perfect matching, and the number of games the exact solver forms. The check does not prove the reduction or NP-hardness. It verifies that the construction behaves as the argument says on the instances tested.

The check covers 47 small instances: 11, 12, 12 and 12 instances at $q = 1$, 2, 3 and 4. The brute-force search finds a perfect matching in 22 of them and none in 25, and the exact solver agrees with it on all 47. The exact solver reports status exact in all 47 rows. The formed count equals $q$ when the brute-force answer is True, and it is below $q$ when the answer is False.

The instances have at most 12 triples, and the check does not test larger instances. At $q = 1$ the generator includes the only possible triple in every instance, so all 11 instances have a perfect matching and the check has no negative case there. The results file records $q$ and the number of triples but not the triples or edges, so the match between the code and the construction is a code-level statement that the file does not show.

## Appendix C. Robustness runs by setting

These tables give the robustness runs of Sections 5.6 and 7.7 setting by setting, on seeds 1700 to 1899 unless a caption says otherwise. "Not run" marks a method that does not run in a $\gamma$ setting. The settings and their factors are listed in Section 5.6.

Table C1. Exploratory. Mean per-seed recovery rate by setting and method, with defined seeds of 200 in parentheses. A comparison is a reliable comparison only where both methods have at least 168 defined seeds.

| Setting | B1 | B2 | B3 | B4 | LR | SG | LQ-Greedy | Rolling |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.284 (178) | 0.301 (182) | 0.258 (180) | 0.248 (187) | 0.479 (192) | 0.571 (180) | 0.634 (190) | 0.565 (190) |
| τ = 0.75 | 0.228 (166) | 0.221 (168) | 0.215 (161) | 0.183 (173) | 0.366 (183) | 0.430 (159) | 0.505 (181) | 0.423 (181) |
| τ = 1.0 | 0.165 (117) | 0.183 (121) | 0.183 (121) | 0.202 (132) | 0.259 (138) | 0.294 (114) | 0.345 (137) | 0.295 (137) |
| γ = 0.5, 1 and 2 | not run | not run | not run | not run | 0.479 (192) | 0.571 (180) | not run | not run |
| p = 0.10 | 0.489 (71) | 0.450 (73) | 0.460 (68) | 0.431 (86) | 0.524 (108) | 0.614 (82) | 0.730 (106) | 0.523 (106) |
| p = 0.20 | 0.380 (143) | 0.382 (150) | 0.370 (144) | 0.340 (160) | 0.491 (169) | 0.575 (147) | 0.681 (169) | 0.551 (169) |
| p = 0.40 | 0.187 (189) | 0.184 (194) | 0.226 (192) | 0.200 (198) | 0.453 (198) | 0.512 (190) | 0.570 (198) | 0.505 (198) |
| p = 0.50 | 0.141 (197) | 0.161 (200) | 0.136 (197) | 0.125 (200) | 0.392 (200) | 0.439 (197) | 0.490 (200) | 0.423 (200) |
| 250 × 5 | 0.248 (72) | 0.248 (76) | 0.267 (73) | 0.243 (79) | 0.334 (81) | 0.349 (69) | 0.416 (81) | 0.377 (81) |
| 250 × 10 | 0.242 (108) | 0.257 (113) | 0.246 (105) | 0.230 (126) | 0.280 (134) | 0.325 (110) | 0.372 (134) | 0.312 (134) |
| 1,000 × 10 | 0.242 (192) | 0.259 (196) | 0.283 (194) | 0.270 (194) | 0.793 (198) | 0.796 (196) | 0.875 (197) | 0.846 (196) |
| 1,000 × 20 | 0.221 (199) | 0.245 (200) | 0.217 (199) | 0.197 (199) | 0.701 (200) | 0.768 (199) | 0.803 (200) | 0.797 (200) |
| 2,000 × 40 | 0.170 (200) | 0.190 (200) | 0.178 (200) | 0.149 (200) | 0.795 (200) | 0.794 (200) | 0.874 (200) | 0.901 (200) |
| Uniform placement | 0.265 (176) | 0.301 (182) | 0.269 (183) | 0.263 (188) | 0.495 (194) | 0.570 (180) | 0.641 (192) | 0.574 (192) |
| Near-field placement | 0.282 (183) | 0.301 (182) | 0.268 (183) | 0.263 (185) | 0.469 (194) | 0.554 (183) | 0.626 (191) | 0.536 (191) |
| Peak-hour arrivals | 0.865 (178) | 0.880 (183) | 0.856 (181) | 0.840 (189) | 0.845 (193) | 0.891 (184) | 0.920 (190) | 0.874 (190) |
| Bursty arrivals | 0.159 (179) | 0.137 (185) | 0.136 (182) | 0.119 (189) | 0.406 (193) | 0.480 (182) | 0.565 (191) | 0.483 (191) |
| Near-kickoff cancellations | 0.030 (198) | 0.036 (198) | 0.023 (198) | 0.028 (198) | 0.388 (200) | 0.418 (200) | 0.514 (200) | 0.239 (196) |
| Correlated cancellations | 0.082 (194) | 0.089 (198) | 0.068 (195) | 0.071 (200) | 0.198 (200) | 0.226 (195) | 0.234 (199) | 0.173 (199) |

Table C2. Descriptive. Mean churn per run / churn per restored game by setting. Churn per restored game divides total churn by total restored games over the 200 seeds. The four baselines move no already-assigned player. The three $\gamma$ settings share one row, because their churn is equal.

| Setting | LR | SG | LQ-Greedy | Rolling |
|---|---|---|---|---|
| Baseline | 0.92 / 0.49 | 2.24 / 1.22 | 2.14 / 0.76 | 32.87 / 23.82 |
| τ = 0.75 | 0.43 / 0.40 | 1.09 / 1.08 | 1.31 / 0.82 | 35.19 / 39.99 |
| τ = 1.0 | 0.14 / 0.38 | 0.35 / 1.23 | 0.55 / 0.96 | 33.17 / 96.14 |
| γ = 0.5, 1 and 2 | 0.92 / 0.49 | 2.24 / 1.22 | not run | not run |
| p = 0.10 | 0.77 / 1.88 | 2.44 / 7.64 | 0.84 / 1.36 | 24.23 / 64.61 |
| p = 0.20 | 0.77 / 0.67 | 2.33 / 2.21 | 1.44 / 0.84 | 29.03 / 30.40 |
| p = 0.40 | 1.12 / 0.44 | 2.17 / 0.83 | 2.98 / 0.82 | 35.41 / 20.83 |
| p = 0.50 | 1.10 / 0.35 | 2.12 / 0.66 | 3.56 / 0.82 | 36.60 / 22.88 |
| 250 × 5 | 0.06 / 0.31 | 0.34 / 1.86 | 0.14 / 0.54 | 17.56 / 100.34 |
| 250 × 10 | 0.14 / 0.42 | 0.97 / 3.03 | 0.66 / 1.18 | 29.84 / 87.75 |
| 1,000 × 10 | 1.98 / 0.37 | 2.30 / 0.46 | 2.68 / 0.42 | 23.43 / 8.66 |
| 1,000 × 20 | 6.42 / 0.68 | 8.19 / 0.93 | 9.43 / 0.75 | 57.37 / 10.55 |
| 2,000 × 40 | 19.77 / 0.73 | 21.45 / 0.90 | 24.95 / 0.71 | 156.44 / 10.90 |
| Uniform placement | 0.85 / 0.47 | 2.26 / 1.29 | 1.94 / 0.70 | 32.88 / 23.74 |
| Near-field placement | 0.81 / 0.45 | 2.25 / 1.30 | 2.00 / 0.74 | 32.85 / 25.97 |
| Peak-hour arrivals | 1.98 / 0.58 | 4.69 / 1.55 | 4.84 / 1.17 | 51.98 / 23.47 |
| Bursty arrivals | 0.74 / 0.45 | 0.95 / 0.58 | 2.20 / 0.86 | 31.83 / 25.98 |
| Near-kickoff cancellations | 1.25 / 0.51 | 2.55 / 1.05 | 2.90 / 0.78 | 39.28 / 52.73 |
| Correlated cancellations | 1.18 / 0.74 | 2.08 / 1.31 | 4.03 / 1.75 | 42.49 / 52.79 |

Table C3. Descriptive. Mean / maximum runtime per replication in seconds, by setting, on one machine. The column B1 to B4 gives the range of the four baselines' mean runtimes. The three $\gamma$ settings share one row, with a range where their values differ. In the two arrival settings the runtime includes building the event stream with a different sampler, which took less than 3 milliseconds per stream on test instances.

| Setting | B1 to B4 (range of mean) | LR | SG | LQ-Greedy | Rolling |
|---|---|---|---|---|---|
| Baseline | 0.057 to 0.062 | 0.072 / 0.153 | 0.049 / 0.108 | 0.172 / 0.329 | 0.474 / 1.558 |
| τ = 0.75 | 0.037 to 0.041 | 0.047 / 0.083 | 0.027 / 0.053 | 0.117 / 0.194 | 0.299 / 2.108 |
| τ = 1.0 | 0.029 to 0.033 | 0.038 / 0.063 | 0.017 / 0.044 | 0.099 / 0.161 | 0.231 / 0.378 |
| γ = 0.5, 1 and 2 | not run | 0.055 to 0.056 / 0.085 to 0.110 | 0.038 / 0.071 to 0.123 | not run | not run |
| p = 0.10 | 0.025 to 0.030 | 0.034 / 0.051 | 0.022 / 0.043 | 0.072 / 0.105 | 0.250 / 1.859 |
| p = 0.20 | 0.035 to 0.039 | 0.045 / 0.070 | 0.030 / 0.058 | 0.104 / 0.209 | 0.322 / 1.328 |
| p = 0.40 | 0.050 to 0.055 | 0.063 / 0.099 | 0.044 / 0.081 | 0.158 / 0.230 | 0.395 / 1.573 |
| p = 0.50 | 0.058 to 0.062 | 0.071 / 0.116 | 0.050 / 0.097 | 0.184 / 0.283 | 0.420 / 0.673 |
| 250 × 5 | 0.011 to 0.016 | 0.017 / 0.031 | 0.008 / 0.017 | 0.037 / 0.058 | 0.094 / 0.156 |
| 250 × 10 | 0.018 to 0.023 | 0.026 / 0.042 | 0.012 / 0.023 | 0.058 / 0.091 | 0.141 / 0.245 |
| 1,000 × 10 | 0.096 to 0.100 | 0.110 / 0.181 | 0.097 / 0.176 | 0.300 / 0.469 | 4.237 / 109.521 |
| 1,000 × 20 | 0.179 to 0.181 | 0.211 / 0.317 | 0.184 / 0.275 | 0.515 / 0.702 | 10.959 / 101.103 |
| 2,000 × 40 | 0.813 to 0.844 | 0.967 / 1.916 | 0.932 / 1.758 | 2.544 / 6.520 | 55.104 / 203.679 |
| Uniform placement | 0.043 to 0.048 | 0.055 / 0.177 | 0.037 / 0.069 | 0.132 / 0.186 | 0.361 / 0.762 |
| Near-field placement | 0.043 to 0.047 | 0.053 / 0.105 | 0.036 / 0.086 | 0.129 / 0.263 | 0.353 / 0.780 |
| Peak-hour arrivals | 0.054 to 0.059 | 0.069 / 0.172 | 0.054 / 0.098 | 0.159 / 0.362 | 1.613 / 39.154 |
| Bursty arrivals | 0.040 to 0.044 | 0.050 / 0.091 | 0.032 / 0.059 | 0.120 / 0.209 | 0.311 / 1.577 |
| Near-kickoff cancellations | 0.041 to 0.045 | 0.049 / 0.071 | 0.035 / 0.065 | 0.122 / 0.169 | 0.383 / 3.377 |
| Correlated cancellations | 0.040 to 0.045 | 0.052 / 0.080 | 0.036 / 0.073 | 0.126 / 0.187 | 0.332 / 0.934 |

Table C4. Descriptive, with uncorrected intervals. LR in each setting minus LR in the baseline setting on the same seeds: mean paired difference (95 percent BCa interval). Recovery uses the seeds defined in both settings, and the formation rate at time zero uses all 200 seeds.

| Setting | Paired seeds (recovery) | Mean per-seed recovery rate | Formation rate at time zero |
|---|---|---|---|
| τ = 0.75 | 181 | -0.120 (-0.172, -0.070) | -0.145 (-0.162, -0.131) |
| τ = 1.0 | 135 | -0.278 (-0.354, -0.198) | -0.330 (-0.350, -0.310) |
| γ = 0.5, 1 and 2 | 192 | 0 (equal on every seed) | 0 (equal on every seed) |
| p = 0.10 | 106 | +0.062 (-0.038, 0.161) | 0 (equal on every seed) |
| p = 0.20 | 164 | +0.034 (-0.036, 0.102) | 0 (equal on every seed) |
| p = 0.40 | 191 | -0.038 (-0.092, 0.015) | 0 (equal on every seed) |
| p = 0.50 | 192 | -0.088 (-0.140, -0.034) | 0 (equal on every seed) |
| 250 × 5 | 78 | -0.074 (-0.199, 0.056) | -0.377 (-0.405, -0.346) |
| 250 × 10 | 131 | -0.193 (-0.277, -0.104) | -0.366 (-0.390, -0.340) |
| 1,000 × 10 | 190 | +0.314 (0.250, 0.375) | +0.278 (0.251, 0.305) |
| 1,000 × 20 | 192 | +0.218 (0.161, 0.277) | +0.228 (0.205, 0.252) |
| 2,000 × 40 | 192 | +0.318 (0.267, 0.369) | +0.341 (0.322, 0.361) |
| Uniform placement | 190 | +0.001 (-0.027, 0.030) | +0.002 (-0.002, 0.005) |
| Near-field placement | 191 | -0.013 (-0.045, 0.019) | +0.001 (-0.003, 0.005) |
| Peak-hour arrivals | 192 | +0.366 (0.316, 0.418) | 0 (equal on every seed) |
| Bursty arrivals | 192 | -0.070 (-0.113, -0.030) | 0 (equal on every seed) |
| Near-kickoff cancellations | 192 | -0.087 (-0.128, -0.044) | 0 (equal on every seed) |
| Correlated cancellations | 192 | -0.274 (-0.317, -0.233) | 0 (equal on every seed) |

Table C5. Descriptive. Eligibility network and event streams by setting, as means over the 200 seeds. Eligible edges are counted in the starting instance. The distance share is the share of player-game pairs that meet the time threshold but lie farther than the 10-mile radius. Accepted cancellations are averaged over the methods of the setting.

| Setting | Eligible edges | Pairs excluded by distance only (%) | Distance to nearest field (miles) | Arrivals | Arrivals per initial player | Cancellations drawn | Accepted cancellations |
|---|---|---|---|---|---|---|---|
| Baseline | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 164.4 | 15.4 |
| τ = 0.75 | 90.5 | 0.03 | 1.54 | 49.4 | 0.099 | 164.4 | 12.9 |
| τ = 1.0 | 61.7 | 0.03 | 1.54 | 49.4 | 0.099 | 164.4 | 9.3 |
| p = 0.10 | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 54.6 | 5.1 |
| p = 0.20 | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 110.4 | 10.6 |
| p = 0.40 | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 219.4 | 20.8 |
| p = 0.50 | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 275.2 | 25.6 |
| 250 × 5 | 29.5 | 0.02 | 2.09 | 40.9 | 0.164 | 87.4 | 4.4 |
| 250 × 10 | 60.2 | 0.03 | 1.57 | 48.9 | 0.195 | 89.5 | 8.3 |
| 1,000 × 10 | 238.0 | 0.03 | 1.50 | 48.8 | 0.049 | 313.9 | 21.5 |
| 1,000 × 20 | 473.1 | 0.04 | 1.09 | 54.3 | 0.054 | 315.7 | 38.6 |
| 2,000 × 40 | 1,899.0 | 0.04 | 0.80 | 56.1 | 0.028 | 616.0 | 83.9 |
| Uniform placement | 118.4 | 0.08 | 1.62 | 49.4 | 0.099 | 164.4 | 15.4 |
| Near-field placement | 118.4 | 0.03 | 0.56 | 49.4 | 0.099 | 164.4 | 15.3 |
| Peak-hour arrivals | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 164.3 | 17.0 |
| Bursty arrivals | 118.4 | 0.02 | 1.54 | 47.0 | 0.094 | 163.7 | 15.4 |
| Near-kickoff cancellations | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 164.4 | 24.9 |
| Correlated cancellations | 118.4 | 0.02 | 1.54 | 49.4 | 0.099 | 184.4 | 34.8 |

Table C6. Exploratory. The five settings with extra seeds, analyzed on all their seeds. This analysis asks for at least 168 defined seeds out of all seeds of the setting, which is a weaker rule than 168 of 200. The repair rule is applied as in Section 5.6. The defined-seed columns give the range over the eight methods.

| Setting | Seeds | Fewest defined seeds, 200 seeds | Defined seeds, all seeds | LR mean per-seed recovery rate | B1 to B4 | LR minus each baseline | Repair rule |
|---|---|---|---|---|---|---|---|
| τ = 0.75 | 250 | 159 of 200 | 196 to 228 of 250 | 0.352 | 0.190 to 0.230 | +0.145 to +0.177 | holds |
| τ = 1.0 | 500 | 114 of 200 | 280 to 343 of 500 | 0.258 | 0.188 to 0.204 | +0.045 to +0.074 | holds |
| p = 0.20 | 250 | 143 of 200 | 179 to 212 of 250 | 0.473 | 0.321 to 0.364 | +0.147 to +0.194 | holds |
| 250 × 10 | 500 | 105 of 200 | 252 to 327 of 500 | 0.274 | 0.249 to 0.273 | +0.008 to +0.036 | does not hold |
| Uniform placement | 250 | 176 of 200 | 222 to 243 of 250 | 0.497 | 0.258 to 0.287 | +0.208 to +0.244 | holds |
