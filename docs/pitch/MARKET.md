# robot-guard: buyer, market and price

Researched 28 Nov 2026. Every market number has a link next to it; our own measurements are in
`results/` and never appear here. The regulation is **our reading, not legal advice**. The price is
a **hypothesis**: no buyer has seen it yet.

**In one paragraph.** The buyer is the system integrator who builds an AI-driven robot cell and
must sign it off for CE marking. From 20 January 2027 the EU Machinery Regulation asks that cell to
identify its safety software, collect evidence of every intervention in it, keep that log for five
years, and, for machines whose behaviour evolves, record safety decisions and never act beyond the
defined task and movement space. robot-guard produces that evidence as a by-product of deciding.
We would charge per robot cell per month, plus a fee per sign-off, priced between what the
integrator already pays for robot data tools ($20 per device per month at Foxglove) and for one
safety sensor (about €2,400 for a SICK safety laser scanner).

## 1. Who buys, and why they cannot skip it

- **The integrator is the manufacturer of the cell (our reading).** A cell is "assemblies of
  machinery … arranged and controlled so that they function as an integral whole"
  (Regulation (EU) 2023/1230, Art. 3(1)(d)). Whoever builds that assembly and puts it on the
  market or into service carries the manufacturer's obligations: risk assessment, technical file,
  EU declaration of conformity, CE marking (Art. 10). Source:
  [EUR-Lex, 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32023R1230).
- **Adding an AI agent later can make you the manufacturer.** "Substantial modification" covers
  changes "by physical or digital means" after the machine was placed on the market that create a
  new hazard or increase a risk (Art. 3 definitions); whoever makes one "shall be considered to be a
  manufacturer" (Art. 18). An integrator that puts an LLM agent in front of an existing cell should
  expect to argue this one (our reading).
- **The person who signs** is the integrator's safety engineer. Their deliverable is the technical
  file and the declaration; our deliverable is the evidence they put in it.
- **Who pays in the end.** The integrator passes our fee into the project price, as it does for
  safety sensors and software licences today. End customers: hospitals, labs, warehouses, factories.
- **How many integrators.** We did not find a count of EU robot integrators. Odense Robotics lists
  "system integrator" as one of six company types in Denmark's 667 robot, automation and drone
  companies, without a split ([Insight Report 2026](https://www.odenserobotics.dk/wp-content/uploads/2026/04/Odense-Robotics-Insight-Report_2026.pdf)).

## 2. What the Machinery Regulation actually says (Annex III), and what we produce

Applies from **20 January 2027**: Art. 54 as corrected by the corrigendum in OJ L 169, 4.7.2023
([EUR-Lex corrigendum](https://eur-lex.europa.eu/eli/reg/2023/1230/corrigendum/2023-07-04/oj/eng);
the original OJ text says 14 January). Quotes below are from the
[consolidated text on EUR-Lex](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32023R1230);
the DGUV/IFA guide
([final version 18 Oct 2026](https://dguv.de/medien/ifa/en/fac/industrial-security/protection_against_corruption_119_121.pdf))
explains 1.1.9 and 1.2.1 (a), (f).

| Item | What it says | What robot-guard produces today | Gap |
|---|---|---|---|
| **1.1.9**, 3rd para | Software and data critical for compliance "shall be identified as such and shall be adequately protected against accidental or intentional corruption". | Policy, guard code and scene each hashed (SHA-256) in every run's first event; the log is hash-chained and signed (Ed25519). | Tamper-evident, not tamper-proof: whoever holds the key can rewrite a whole run. Key custody not designed. |
| **1.1.9**, 4th para | The machine "shall identify the software installed on it that is necessary for it to operate safely, and shall be able to provide that information at all times". | `run.start` records `git_sha`, `guard_code_sha256`, `policy_sha256`, `mjcf_sha256`. | No on-machine "show me now" view yet; it is in the log and the review page. |
| **1.1.9**, 5th para | The machine "shall collect evidence of a legitimate or illegitimate intervention in the software or a modification of the software … or its configuration". | Every policy change gets a new hash; approval is bound to the hash; policy-hash history on the review page. | Covers our software and policy, not the robot controller's firmware. |
| **1.2.1 (a)** | Control systems withstand "reasonably foreseeable malicious attempts from third parties leading to a hazardous situation". | The guard never reads text; scenario S3 (prompt injection, scripted agent) is blocked by the same rules. | We have no number for how often live Claude falls for an injection. |
| **1.2.1 (f)** | "the tracing log of the data generated in relation to an intervention and of the versions of safety software uploaded … is enabled for five years after such upload". | The log format and verify tool. | Five-year retention is a storage policy we have not built. |
| **1.2.1**, machines with "fully or partially self-evolving behaviour or logic" (a) | "they shall not cause the machinery … to perform actions beyond its defined task and movement space". | Keep-out zones and speed rules checked on the whole arm along the path that will run, before motion. | Zones are static boxes; moving people need tracked zones. |
| same, (b) | "recording of data on the safety related decision-making process … is enabled and that such data is retained for one year after its collection". | Every guard decision, its inputs and its reason are logged, and replay re-computes them. | Retention policy as above. |
| same, (c) | "it shall be possible at all times to correct the machinery". | Software hold (stop streaming, torque on). | Not a rated safety stop. |
| **1.1.6 (g)** | Ergonomics: where relevant, a machine with self-evolving behaviour is adapted "to communicate its planned actions (such as what it is going to do and why) to operators in a comprehensible manner". | The "Why?" page: causal chain from the operator's words to physics, each step a logged event. | Written for the engineer after the fact, not for the operator during the move. |
| **Annex I Part A, items 5 and 6** | Safety components and embedded systems "with fully or partially self-evolving behaviour using machine learning approaches ensuring safety functions" need third-party conformity assessment. Recital 55: those provisions "should not apply to software incapable of learning or evolving". | The guard is deterministic code that does not learn; the agent that may count as self-evolving sits outside the safety function. | Whether an LLM planner counts as "self-evolving" is not defined in the text we read; a notified body decides. |
| **Annex II item 18, Annex I Part B item 17** | "Software ensuring safety functions" is listed as a safety component; "Logic units to ensure safety functions" are a Part B category. | We state we are not a certified safety function and do not replace a rated stop. | Selling robot-guard *as* a safety function would make it a safety component with its own conformity assessment. That is a product decision for later, not a claim today. |

The draft harmonised standard for 1.1.9 and 1.2.1 (a), (f) is prEN 50742 (named in the DGUV/IFA
guide above; [EVS listing](https://www.evs.ee/en/pren-50742-2025)).

## 3. Market size

Units and value, all from the publishers' own pages:

| What | Number | Source |
|---|---|---|
| Industrial robots installed worldwide, 2025 | 603,307 (+11%) | [IFR World Robotics 2026, executive summary](https://ifr.org/img/worldrobotics/Executive_Summary_WR_2026_-_Industrial_Robots.pdf) |
| Installed in Europe, 2025 | 73,054 (−14%) | same |
| Operational stock worldwide, end 2025 | 5,079,078 | same |
| Forecast installations | 655,000 in 2026, 806,000 in 2029 | same |
| Market value of robot installations, 2025 | US$18.6bn (robots only) | same |
| Cobot shipments, 2025 | about 57,000, revenue over $1.2bn | Interact Analysis via [Robotics 24/7, 4 Jun 2026](https://www.robotics247.com/article/report-17.3-growth-forecast-for-collaborative-robot-shipments-from-2025-30) |
| Cobot forecast, 2030 | 128,918 units, revenue over $2.3bn | same |
| SICK (sensors incl. safety scanners), sales 2025 | €1.85bn | [SICK key figures](https://www.sick.com/us/en/ifrs-figures-for-the-sick-group/w/key) |
| Pilz (safety automation), turnover 2024 | €341.1m (−21%) | [Pilz press release, 20 May 2025](https://www.pilz.com/en-INT/company/press/messages/articles/245598) |

The IFR itself says general-purpose physical AI is not yet industry-grade (same summary), so we
cannot source how many new cells are AI-driven. Arithmetic instead of a forecast, at our price
hypothesis of €2,400 per cell per year and counting one robot as one cell (an upper bound on cells):

| Share of one year's installations that are AI-driven cells | Europe (73,054) | World (603,307) |
|---|---|---|
| 1% | 731 cells, about €1.8m a year | 6,033 cells, about €14.5m a year |
| 10% | 7,305 cells, about €17.5m a year | 60,331 cells, about €145m a year |

Each year's cohort adds to the last, since the log must stay for five years. The point is not the
total: the money is in the existing safety and compliance budget per cell, and the regulation
makes the evidence part of that budget mandatory.

## 4. Comparables: what they do, how they charge, how big they got

| Company | What it does | How it charges | How big | Lesson for us |
|---|---|---|---|---|
| **Veo Robotics** (US) | FreeMove: 3D sensors around a workcell that slow or stop large industrial robots when people come near; PLd Cat. 3 by TÜV Rheinland | Sold as a system per workcell (no public price) | Raised about $57m; Symbotic bought substantially all assets for **$8.7m**, closed 19 Jul 2024 ([The Robot Report](https://www.therobotreport.com/symbotic-acquires-veo-robotics/), [Symbotic](https://ir.symbotic.com/news-releases/news-release-details/symbotic-acquires-veo-robotics-enhance-efficiency-and-safety)) | Buyers want person-aware safety, but a hardware safety product sold cell by cell was hard to scale. We sell software on top of the rated hardware, not instead of it. |
| **Foxglove** (US) | Data and observability for robotics: record, search, replay, evaluate | Public price: Pro $20/month base, then **$42 per developer seat** and **$20 per connected device per month** beyond 5; Enterprise custom ([pricing](https://foxglove.dev/pricing)) | $40m Series B led by Bessemer, 11 Nov 2025; names NVIDIA, Amazon, Wayve, Anduril among users ([blog](https://www.foxglove.dev/blog/foxglove-series-b)) | Robot teams already pay per device per month for data tools. Foxglove sees; it does not stop a motion or produce a signed evidence chain. We export MCAP so our incidents open in it. |
| **Rerun** (Stockholm) | Open-source multimodal data stack for physical AI | Open source; we found no public price | $17m seed led by Point Nine, 20 Mar 2025 ([press release](https://www.globenewswire.com/news-release/2025/03/20/3046617/0/en/Rerun-Raises-17M-to-Build-the-Data-Infrastructure-Powering-the-Physical-AI-Revolution.html)) | A Nordic robot-data company raised on developer adoption. We use it for replay. |
| **Pilz** (Germany) | Safety relays, safety controllers, sensors, safety consulting | Hardware and services | €341.1m turnover 2024 ([press release](https://www.pilz.com/en-INT/company/press/messages/articles/245598)) | Safety is a real budget line: a family company lives on it. Their rated stop sits below us. |
| **SICK** (Germany) | Sensors, including safety laser scanners and light curtains | Hardware: one nanoScan3 safety laser scanner is **€2,416.43** ex VAT at RS Ireland (seen 28 Nov 2026, [RS 285-6790](https://ie.rs-online.com/web/p/light-detection-and-ranging/2856790)) | €1.85bn sales 2025 ([key figures](https://www.sick.com/us/en/ifrs-figures-for-the-sick-group/w/key)) | The price of one safety sensor is our anchor: integrators already buy several per cell. |
| **FORT Robotics** (US) | Safety controllers and wireless e-stops for autonomous machines | Hardware plus platform | $60.5m total funding after an $18.9m Series B extension, Aug 2025 ([PR Newswire](https://tools.prnewswire.com/en-us/live/20813/release/20250807EN45821)) | Rated stop hardware for autonomy is fundable; we sit above it and decide whether a command may run. |
| **Realtime Robotics** (US) | Collision-free motion planning for industrial arms | Software plus a dedicated processor | Over $60m raised ([The Robot Report](https://www.therobotreport.com/realtime-robotics-funding-motion-planning-software/)) | Plans safe motion for known cells; no policy guard between an AI agent and the arm, no evidence log. |
| **Robocurve** (US) | Independent evaluations of how well AI models control robots | Not public | YC Summer 2026; $10m seed reported Sep 2026 ([The AI Insider](https://theaiinsider.tech/2026/09/15/robocurve-raises-10m-in-seed-funding-to-expand-independent-robotics-benchmarking/)) | Investors fund trust in robot AI. Robocurve scores models offline; we gate and record a deployed cell. |
| **RoboGuard** (Penn, CMU; research) | Turns safety rules into temporal logic and checks the LLM's plan | Research code | IEEE RA-L 2026 ([arXiv 2503.07885](https://arxiv.org/abs/2503.07885)) | Checks symbolic plans, not continuous motion; could sit in front of us. |
| **AgriRobot** (Denmark) | Safety software for autonomous agricultural machines, with SICK as sensor partner | Not public | Named in the Odense Robotics Insight Report 2026 | Safety software for autonomous machines is already a Danish business. |

## 5. Pricing hypothesis

Not validated with any buyer. Two parts:

1. **€200 per robot cell per month** (€2,400 a year): guard, black box, Incident Review, policy
   approvals and five-year log retention, per cell in operation.
2. **€5,000 evidence pack per conformity sign-off**: the log, seal and policy history mapped to
   the Annex III items in section 2, replay report, approval records, ready for the technical file.

Anchors, each with a source:

| Anchor | Price | Why it bounds us |
|---|---|---|
| Foxglove connected device | $20 per device per month ([pricing](https://foxglove.dev/pricing)) | Floor: data tools that see but do not stop or certify anything. We charge about ten times that because the output is evidence the integrator must deliver. |
| One SICK nanoScan3 safety scanner | €2,416.43 ex VAT, one-off ([RS](https://ie.rs-online.com/web/p/light-detection-and-ranging/2856790)) | A year of robot-guard costs about one safety sensor, a purchase safety engineers already approve per cell. |
| CE marking budget, machinery | From €12,000 self-declared, from €36,000 on the high-risk list incl. €10,000–30,000 notified body; documentation support €800–15,000 per product (consultancy estimate, [GetReady Compliance, 5 Oct 2026](https://getreadycompliance.eu/ce-marking-cost/)) | The evidence pack sits inside the documentation-support range it would replace part of. |

What would prove it wrong: an integrator's safety engineer who will not pay more than a data tool
for the log, or a notified body that does not accept our log as evidence. The pilot in the ask
measures both, plus the hours saved writing the evidence section of the technical file.

## 6. Why us, and not Foxglove, Veo or the robot maker

- **Foxglove and Rerun** record and show what happened. They do not decide whether a command may run,
  and they do not keep a signed chain that ties each decision to an approved policy hash. We are a
  data source for them (MCAP export), not a replacement.
- **Veo-style sensing and Pilz/SICK hardware** are the rated safety functions. They stop the arm when
  a person is close; they do not know what an AI agent asked for, which rule applied, or who
  approved it. We sit above them, and on a real cell their sensor becomes our independent witness.
- **The robot maker** guards its own arm. An integrator mixes arms (UR, ABB, FANUC, SO-101) and AI
  models, and needs one neutral layer and one evidence format a notified body reads once.
- **What we have that they don't:** the whole-arm check on the path that will run, and the evidence
  chain. What we don't have: a real arm tested under the guard, a rated stop, a customer.

## 7. The Danish angle: Odense

- **Size of the cluster:** 667 robot, automation and drone companies in Denmark, 20,300 employees in
  total, turnover EUR 4.8 billion in 2024 (+4.4%), exports EUR 2.6 billion, 380+ members in Odense
  Robotics ([Insight Report 2026](https://www.odenserobotics.dk/wp-content/uploads/2026/04/Odense-Robotics-Insight-Report_2026.pdf)).
- **AI is what they are looking at:** 58% of companies in that survey name AI as the key trend for
  the coming year and 20% name embodied AI (same report).
- **Universal Robots** (Odense) reached 100,000 cobots sold in 2025
  ([UR history](https://www.universal-robots.com/about-us/history/)). Teradyne bought UR in 2015 for
  $285m ([The Robot Report](https://www.therobotreport.com/teradyne-buys-co-robot-maker-universal-robots-for-285m/))
  and Odense's **MiR** in 2018 for $148m upfront plus an earn-out
  ([The Robot Report](https://www.therobotreport.com/teradyne-acquires-mir-272m/)). Teradyne's
  Robotics group (UR and MiR) had $89m revenue in Q4 2025
  ([Teradyne results, 2 Feb 2026](https://investors.teradyne.com/news-events/press-releases/detail/433)).
- **Why start there:** the arms many European integrators deploy are designed in Odense, the
  integrators meet in the Odense Robotics network, and a Danish safety-software company (AgriRobot)
  already works with SICK there. Our first pilot target is a Danish integrator building cells on
  UR or MiR, found through that network.

## 8. What we do not know yet

- Whether integrators will pay per cell, per project, or only through the robot maker.
- Whether a notified body accepts a hash-chained, signed log as the 1.1.9 and 1.2.1 (f) evidence.
- Whether an LLM planner counts as "self-evolving behaviour or logic" under the Regulation.
- How many cells will be AI-driven in 2027; nobody we found has measured it.
