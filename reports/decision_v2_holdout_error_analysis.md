# Error analysis: decision-v2 on holdout_v1 (final evaluation)

Holdout_v1 was written before decision-v2 was trained and was not used for training, temperature, review rules or any setting. This report was generated once, after all of those were fixed. Every example is synthetic.

- Examples: 100, wrong: 19 (accuracy 0.81)
- `auto`: 80 (9 of them wrong); `needs_review`: 20 (10 of them wrong)

## Interpretation (written after the single holdout run; nothing was changed because of it)

**Headline: decision-v2 is not measurably better than decision-v1 on this holdout.** Both score accuracy 0.81 and route 80 of 100 emails `auto` with 9 of those wrong. The Phase 2.5 gains seen on validation/calibration did not carry over.

Where the 19 errors come from:

| Group | Errors | What the evidence shows |
|---|---|---|
| HR applicants written formally | 7 of 20 HR (recall 0.65) | `dear`, `please`, `team`, `interview` push to **other**: the added emails *from* HR ("Dear candidate", "HR team", "please confirm") taught formal email words as `other` cues. `development` (as in "learning and development") and `notice period` push to **developer**. |
| Recruiters mentioning tech roles | 2 of 3 | `qa`, `testers`, `period` outweigh recruiter words; recruiter vocabulary (`agency`, `positions`) is unknown. |
| Spurious single words | e.g. ho-oth-006, ho-dev-009 | `resume` alone gives ui_ux 0.99 for a subject "Resume" / body "PFA"; `check` gives other 0.87 for a Node developer. One word decides with near-certainty. |
| Job-alert / unsupported role | 3 | `qa`, `hiring` -> tester; `like`, `hello` -> developer for a sales manager; `technical` -> developer for a content writer. |
| Unknown vocabulary in a new voice | most errors | `greetings`, `considered`, `express`, `interest`, `be`, `wish`: the holdout's email phrasing was rare in training, so many words are `<UNK>`. |

What worked: freshers (8/8), subject-only role (4/4), notice/CTC boilerplate (4/4), manual testing (5/5), frontend-vs-design (3/3), dev+QA mixed (5/6), emails from HR (3/3).

Calibration on the holdout: with T = 0.70 (fitted on the calibration split) NLL got slightly worse (0.565 -> 0.585) and ECE slightly better (0.090 -> 0.072). No meaningful improvement; the temperature is unstable across seeds (0.70 to 2.46) and this seed's value is the outlier below 1.

Review rules: chosen to reach 95% auto accuracy on the calibration split, they gave 89% on the holdout (71/80). Half of the `needs_review` emails were wrong (10/20), so the rules do concentrate errors, but they do not stop confident ones.

## Every incorrect prediction

### ho-dev-007 (dev_plus_qa)

**Text:** Hello, I spent my first year in the industry as a manual tester and then moved to development. Since 2023 I have been building Android apps in Kotlin. I would like to be considered for the Android developer role.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Developer | Tester | 0.45 | Developer (0.45) | 0.01 | `needs_review` |

- Words pushing toward **tester**: `tester` (-0.45), `manual` (-0.40), `in` (-0.16)
- Words pushing toward **developer** (expected): `developer` (-0.37), `like` (-0.32), `development` (-0.28)
- Unknown words: be, considered, first, industry, since, spent
- Automatic notes: leaned on 'tester', 'manual', 'in' for tester; 6 unknown word(s): be, considered, first, industry, since, spent; gold developer was the runner-up

### ho-dev-009 (short_informal)

**Text:** hey, saw ur post for node developer. i have 2 yrs exp in express, mongo and aws lambda. pls check my resume. thx

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Developer | Other | 0.87 | Developer (0.06) | 0.81 | `auto` |

- Words pushing toward **other**: `check` (-0.75), `lambda` (-0.03), `pls` (-0.03)
- Words pushing toward **developer** (expected): `developer` (-0.06), `for` (-0.04), `my` (-0.04)
- Unknown words: express, hey, lambda, mongo, node, pls, saw, thx, ur
- Automatic notes: leaned on 'check', 'lambda', 'pls' for other; 9 unknown word(s): express, hey, lambda, mongo, node, pls; gold developer was the runner-up; NOT caught by the review rules

### ho-dev-012 (frontend)

**Text:** Dear Sir, I am writing to express my interest in the web developer vacancy. I have experience in HTML, CSS, JavaScript, Bootstrap and PHP and I have built websites for local businesses.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Developer | Other | 0.40 | Developer (0.35) | 0.05 | `needs_review` |

- Words pushing toward **other**: `dear` (-0.33), `sir` (-0.10), `for` (-0.07)
- Words pushing toward **developer** (expected): `developer` (-0.27), `my` (-0.15), `web` (-0.15)
- Unknown words: bootstrap, businesses, express, interest, local
- Automatic notes: leaned on 'dear', 'sir', 'for' for other; 5 unknown word(s): bootstrap, businesses, express, interest, local; gold developer was the runner-up

### ho-tst-013 (dear_hr_salutation)

**Subject:** QA position  
**Text:** Hi HR, I am an API tester with 3 years of experience in Postman, Newman and RestAssured. I have attached my resume. Kindly let me know if there is a suitable opening.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Tester | Other | 0.65 | Tester (0.30) | 0.35 | `needs_review` |

- Words pushing toward **other**: `suitable` (-0.46), `hr` (-0.17), `i` (-0.06)
- Words pushing toward **tester** (expected): `qa` (-0.21), `tester` (-0.16), `let` (-0.07)
- Unknown words: newman, restassured, there
- Automatic notes: leaned on 'suitable', 'hr', 'i' for other; 3 unknown word(s): newman, restassured, there; gold tester was the runner-up

### ho-tst-016 (qa_automation)

**Subject:** Application: Performance Tester  
**Text:** Greetings! I run load and stress tests with JMeter, analyse response times and report bottlenecks to the engineering team. Please find my profile attached.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Tester | Other | 0.71 | Tester (0.26) | 0.45 | `needs_review` |

- Words pushing toward **other**: `team` (-0.17), `find` (-0.05), `jmeter` (-0.04)
- Words pushing toward **tester** (expected): `tester` (-0.24), `and` (-0.09), `run` (-0.08)
- Unknown words: bottlenecks, greetings, jmeter, load, performance, response, stress, times
- Automatic notes: leaned on 'team', 'find', 'jmeter' for other; 8 unknown word(s): bottlenecks, greetings, jmeter, load, performance, response; gold tester was the runner-up

### ho-uix-003 (dear_hr_salutation)

**Subject:** Job application  
**Text:** Dear HR Team, I wish to apply for the UX Designer role. I have redesigned booking flows for travel apps and tested them with users. Looking forward to your reply.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| UI/UX | Other | 0.57 | UI/UX (0.21) | 0.36 | `needs_review` |

- Words pushing toward **other**: `dear` (-0.43), `reply` (-0.20), `booking` (-0.13)
- Words pushing toward **ui_ux** (expected): `designer` (-0.20), `hr` (-0.19), `ux` (-0.09)
- Unknown words: booking, travel, wish
- Automatic notes: leaned on 'dear', 'reply', 'booking' for other; 3 unknown word(s): booking, travel, wish; gold ui_ux was the runner-up

### ho-uix-007 (ux)

**Text:** Hello, I am a UX researcher who plans interviews, usability studies and surveys, and turns findings into design recommendations. I would like to be considered for the UX research role.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| UI/UX | Developer | 0.49 | Other (0.27) | 0.22 | `needs_review` |

- Words pushing toward **developer**: `into` (-0.42), `like` (-0.34), `a` (-0.26)
- Words pushing toward **ui_ux** (expected): `into` (-0.16), `interviews` (-0.15), `design` (-0.11)
- Unknown words: be, considered, findings, recommendations, surveys, turns
- Automatic notes: leaned on 'into', 'like', 'a' for developer; 6 unknown word(s): be, considered, findings, recommendations, surveys, turns

### ho-hr-001 (hr_executive)

**Subject:** Applying for the post of HR Executive  
**Text:** Hello Sir, Greetings of the day. I am Lakshmi from Salem. I have 3 years of experience in recruitment, onboarding, attendance and payroll coordination. Kindly go through my resume. Thanks and regards, Lakshmi

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Developer | 0.42 | HR (0.24) | 0.19 | `needs_review` |

- Words pushing toward **developer**: `onboarding` (-0.17), `3` (-0.16), `resume` (-0.13)
- Words pushing toward **hr** (expected): `hr` (-0.22), `onboarding` (-0.14), `i` (-0.12)
- Unknown words: day, greetings, lakshmi, salem, thanks, through
- Automatic notes: leaned on 'onboarding', '3', 'resume' for developer; 6 unknown word(s): day, greetings, lakshmi, salem, thanks, through; gold hr was the runner-up

### ho-hr-002 (recruiter_mentions_tech)

**Subject:** Resume for Talent Acquisition  
**Text:** Hi, I handle end to end hiring for IT roles including developers, testers and designers, and I manage agency partners. Open to talent acquisition positions. Notice period 30 days.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Developer | 0.80 | UI/UX (0.13) | 0.67 | `auto` |

- Words pushing toward **developer**: `period` (-0.37), `notice` (-0.04), `30` (-0.03)
- Words pushing toward **hr** (expected): `acquisition` (-0.02), `it` (-0.02), `handle` (-0.02)
- Unknown words: agency, partners, positions
- Automatic notes: leaned on 'period', 'notice', '30' for developer; 3 unknown word(s): agency, partners, positions; gold hr got almost nothing (0.04); NOT caught by the review rules

### ho-hr-008 (hr_operations)

**Subject:** Payroll Executive application  
**Text:** I process monthly payroll, reimbursements, PF and TDS for 600 employees and answer salary queries. Please consider me for the payroll HR opening.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Other | 0.77 | HR (0.15) | 0.62 | `auto` |

- Words pushing toward **other**: `please` (-0.63), `opening` (-0.34), `tds` (-0.25)
- Words pushing toward **hr** (expected): `hr` (-0.12), `executive` (-0.11), `payroll` (-0.06)
- Unknown words: answer, queries, reimbursements, tds
- Automatic notes: leaned on 'please', 'opening', 'tds' for other; 4 unknown word(s): answer, queries, reimbursements, tds; gold hr was the runner-up; NOT caught by the review rules

### ho-hr-011 (hr_generalist)

**Subject:** Interested in L&D role  
**Text:** Good evening, I design induction and leadership training programs and measure training impact. Attaching my CV for the learning and development position.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Developer | 0.80 | Other (0.14) | 0.66 | `auto` |

- Words pushing toward **developer**: `development` (-0.67), `in` (-0.20), `and` (-0.14)
- Words pushing toward **hr** (expected): `programs` (-0.00), `interested` (-0.00), `i` (-0.00)
- Unknown words: attaching, d, evening, impact, induction, l, leadership, learning, measure, training
- Automatic notes: leaned on 'development', 'in', 'and' for developer; 10 unknown word(s): attaching, d, evening, impact, induction, l; gold hr got almost nothing (0.00); NOT caught by the review rules

### ho-hr-012 (hr_executive)

**Text:** Dear Sir, I am writing to express my interest in the HR assistant vacancy. I have experience in maintaining employee records, joining formalities and interview coordination.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Other | 0.93 | HR (0.05) | 0.89 | `auto` |

- Words pushing toward **other**: `dear` (-0.38), `interview` (-0.18), `experience` (-0.07)
- Words pushing toward **hr** (expected): `assistant` (-0.04), `hr` (-0.03), `i` (-0.01)
- Unknown words: express, interest, maintaining
- Automatic notes: leaned on 'dear', 'interview', 'experience' for other; 3 unknown word(s): express, interest, maintaining; gold hr got almost nothing (0.05); NOT caught by the review rules

### ho-hr-016 (hr_generalist)

**Subject:** Application: Employee Engagement Specialist  
**Text:** Greetings! I plan engagement surveys, recognition programs and team events, and track engagement scores. Please find my profile attached.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Other | 0.93 | HR (0.06) | 0.87 | `auto` |

- Words pushing toward **other**: `please` (-0.27), `team` (-0.25), `track` (-0.16)
- Words pushing toward **hr** (expected): `engagement` (-0.02), `find` (-0.01), `my` (-0.00)
- Unknown words: events, greetings, recognition, scores, surveys, track
- Automatic notes: leaned on 'please', 'team', 'track' for other; 6 unknown word(s): events, greetings, recognition, scores, surveys, track; gold hr was the runner-up; NOT caught by the review rules

### ho-hr-018 (recruiter_mentions_tech)

**Subject:** Recruitment role  
**Text:** Hi, I am a recruiter. I have closed 40 positions this year for React developers, UI designers and QA testers. I can join in 2 weeks.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| HR | Tester | 0.56 | UI/UX (0.22) | 0.34 | `needs_review` |

- Words pushing toward **tester**: `qa` (-0.47), `testers` (-0.12), `can` (-0.07)
- Words pushing toward **hr** (expected): `recruiter` (-0.02), `recruitment` (-0.02), `developers` (-0.01)
- Unknown words: positions, weeks
- Automatic notes: leaned on 'qa', 'testers', 'can' for tester; 2 unknown word(s): positions, weeks; gold hr got almost nothing (0.02)

### ho-oth-005 (job_alert_spam)

**Subject:** Hiring alert  
**Text:** Hi there, 120 companies are hiring React developers, QA engineers and UX designers near you. Apply with one click on our app.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Other | Tester | 0.75 | Other (0.24) | 0.52 | `auto` |

- Words pushing toward **tester**: `qa` (-0.70), `companies` (-0.50), `hiring` (-0.30)
- Words pushing toward **other** (expected): none
- Unknown words: alert, click, engineers, near, one, there
- Automatic notes: leaned on 'qa', 'companies', 'hiring' for tester; 6 unknown word(s): alert, click, engineers, near, one, there; gold other was the runner-up; NOT caught by the review rules

### ho-oth-006 (unclear)

**Subject:** Resume  
**Text:** PFA

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Other | UI/UX | 0.99 | Developer (0.01) | 0.99 | `auto` |

- Words pushing toward **ui_ux**: `resume` (-0.99), `pfa` (-0.10)
- Words pushing toward **other** (expected): `pfa` (-0.00)
- Unknown words: pfa
- Automatic notes: leaned on 'resume', 'pfa' for ui_ux; 1 unknown word(s): pfa; gold other got almost nothing (0.00); NOT caught by the review rules

### ho-oth-007 (unsupported_role)

**Text:** Hello, I am a sales manager with 6 years in B2B software sales and I have exceeded targets every year. I would like to be considered for your sales manager role.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Other | Developer | 0.74 | Other (0.21) | 0.52 | `auto` |

- Words pushing toward **developer**: `like` (-0.26), `hello` (-0.20), `6` (-0.19)
- Words pushing toward **other** (expected): `every` (-0.17), `am` (-0.11), `your` (-0.07)
- Unknown words: be, considered, exceeded, targets
- Automatic notes: leaned on 'like', 'hello', '6' for developer; 4 unknown word(s): be, considered, exceeded, targets; gold other was the runner-up; NOT caught by the review rules

### ho-oth-018 (referral)

**Subject:** Referral  
**Text:** Hi, my cousin is a React developer and is looking for a job. Can I send you her resume? I can join the referral program too.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Other | Developer | 0.54 | Other (0.37) | 0.17 | `needs_review` |

- Words pushing toward **developer**: `developer` (-0.42), `react` (-0.18), `my` (-0.17)
- Words pushing toward **other** (expected): `referral` (-0.22), `the` (-0.08), `is` (-0.06)
- Unknown words: cousin, her, program, send, too
- Automatic notes: leaned on 'developer', 'react', 'my' for developer; 5 unknown word(s): cousin, her, program, send, too; gold other was the runner-up

### ho-oth-020 (unsupported_role)

**Text:** I am a content writer and copy editor with 3 years of experience writing technical blogs. Applying for your content writer post.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Other | Developer | 0.71 | Other (0.26) | 0.46 | `needs_review` |

- Words pushing toward **developer**: `technical` (-0.31), `and` (-0.24), `with` (-0.21)
- Words pushing toward **other** (expected): `your` (-0.17), `am` (-0.12), `post` (-0.08)
- Unknown words: blogs, copy, editor
- Automatic notes: leaned on 'technical', 'and', 'with' for developer; 3 unknown word(s): blogs, copy, editor; gold other was the runner-up

