# Error analysis: decision-v1 on dev_test_v1 (contaminated test set)

**Status: this test set is CONTAMINATED.** It was inspected twice during decision-v1 development, so it is not used to choose anything from Phase 2.5 on. This report describes decision-v1 (uncalibrated, temperature 1.0) exactly as it was; no test example was changed.

Pattern across the 6 errors: the model behaves like a weighted keyword counter. In 4 of 6 errors the strongest evidence is a word that does not name a role (`hr` in a greeting, `but`, `current`, `write`), and in 5 of 6 the decisive role words were unknown (seen fewer than 2 times in training). 5 of 6 errors were routed `auto` with confidence 0.68-0.88: the review rules did not catch confident mistakes.

- Examples: 30, wrong: 6 (accuracy 0.80)
- `auto`: 24 (5 of them wrong); `needs_review`: 6 (1 of them wrong)

## Every incorrect prediction

### dev-0011 (dev_plus_qa)

**Subject:** Software Engineer application  
**Text:** I have 1 year of experience as a developer and 1 year in manual testing. I now want to work full time as a software developer writing Node.js code.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Developer | Tester | 0.68 | Developer (0.26) | 0.42 | `auto` |

- Words pushing toward **tester**: `manual` (-0.27), `testing` (-0.13), `i` (-0.06)
- Words pushing toward **developer** (expected): `developer` (-0.06), `as` (-0.03), `software` (-0.03)
- Unknown words: none
- Automatic notes: leaned on 'manual', 'testing', 'i' for tester; gold developer was the runner-up; NOT caught by the review rules
- **Likely reason:** Keyword counting, not intent. 'manual' + 'testing' outweigh 'developer'; the model cannot read 'I now want to work full time as a software developer' as the deciding sentence. Mixed dev+QA profiles need more training examples where the stated target role decides.

### dev-0019 (addressed_to_hr)

**Subject:** Application: Web Developer  
**Text:** Dear HR, I am writing to apply for the web developer role advertised on LinkedIn. I am skilled in JavaScript, Node.js and MongoDB.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Developer | HR | 0.88 | Tester (0.10) | 0.78 | `auto` |

- Words pushing toward **hr**: `hr` (-0.81), `skilled` (-0.12), `dear` (-0.05)
- Words pushing toward **developer** (expected): `node.js` (-0.00), `mongodb` (-0.00), `javascript` (-0.00)
- Unknown words: advertised, linkedin, mongodb
- Automatic notes: leaned on 'hr', 'skilled', 'dear' for hr; 3 unknown word(s): advertised, linkedin, mongodb; gold developer got almost nothing (0.00); NOT caught by the review rules
- **Likely reason:** Spurious cue: the salutation 'Dear HR' alone moves HR by 0.81. In training, the token 'hr' appears almost only in hr-labelled emails, so the model learned 'hr' => HR applicant. Exactly the 'HR applicant vs email mentioning HR' confusion. The real evidence (javascript, node.js) barely registers, and mongodb/linkedin are unknown.

### dev-0035 (full_stack)

**Subject:** Developer role - immediate joiner  
**Text:** Immediate joiner, 4 years as a full stack developer in Angular and Spring Boot, current CTC 6 LPA.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Developer | Tester | 0.75 | HR (0.09) | 0.67 | `auto` |

- Words pushing toward **tester**: `current` (-0.20), `stack` (-0.14), `years` (-0.12)
- Words pushing toward **developer** (expected): `developer` (-0.02), `stack` (-0.00), `6` (-0.00)
- Unknown words: angular, boot, spring
- Automatic notes: leaned on 'current', 'stack', 'years' for tester; 3 unknown word(s): angular, boot, spring; NOT caught by the review rules
- **Likely reason:** Template memorization: 'immediate joiner ... current CTC N LPA' appears in one training example per class (the tester one is in train), and 'current' becomes tester evidence. The real skills (angular, spring, boot) are unknown words (seen once or never in train, dropped by min_word_count=2).

### tst-0009 (dev_plus_qa)

**Subject:** SDET application  
**Text:** I am an SDET. I write Python and Pytest automation, and I also contribute small fixes to the product code, but my role is quality engineering.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Tester | Developer | 0.83 | Tester (0.08) | 0.75 | `auto` |

- Words pushing toward **developer**: `but` (-0.44), `product` (-0.13), `write` (-0.09)
- Words pushing toward **tester** (expected): `an` (-0.03), `role` (-0.02), `but` (-0.01)
- Unknown words: contribute, fixes, pytest, sdet
- Automatic notes: leaned on 'but', 'product', 'write' for developer; 4 unknown word(s): contribute, fixes, pytest, sdet; gold tester was the runner-up; NOT caught by the review rules
- **Likely reason:** Spurious function word: 'but' (-0.44) pushes developer, learned from a training developer email '... but I am applying only for the software developer post'. Plus 'write'/'product' code-ish words. The decisive words (sdet, pytest) are unknown.

### tst-0024 (manual_testing)

**Text:** Hello, I am interested in the quality assurance analyst job. I have experience in test planning, test execution and defect life cycle.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Tester | HR | 0.53 | Other (0.36) | 0.16 | `needs_review` |

- Words pushing toward **hr**: `analyst` (-0.47), `in` (-0.47), `i` (-0.34)
- Words pushing toward **tester** (expected): `analyst` (-0.09), `in` (-0.08), `test` (-0.06)
- Unknown words: assurance, cycle, defect, execution, life, planning
- Automatic notes: leaned on 'analyst', 'in', 'i' for hr; 6 unknown word(s): assurance, cycle, defect, execution, life, planning
- **Likely reason:** Vocabulary gap: 6 of the tester words (assurance, defect, execution, planning, cycle, life) are unknown, so almost nothing tester-specific is left; 'analyst' was learned from an HR analyst example. The review rules did catch this one (margin 0.16).

### oth-0013 (unsupported_role)

**Subject:** Content Writer  
**Text:** I write SEO blog posts and website content. Please consider me for the content writer opening.

| Expected | Predicted | Confidence | Second-best | Margin | Status |
|---|---|---|---|---|---|
| Other | Developer | 0.79 | UI/UX (0.08) | 0.71 | `auto` |

- Words pushing toward **developer**: `write` (-0.79), `and` (-0.09), `i` (-0.09)
- Words pushing toward **other** (expected): `me` (-0.04), `website` (-0.03), `the` (-0.02)
- Unknown words: blog, content, posts, seo, writer
- Automatic notes: leaned on 'write', 'and', 'i' for developer; 5 unknown word(s): blog, content, posts, seo, writer; gold other got almost nothing (0.05); NOT caught by the review rules
- **Likely reason:** Unsupported role with tech-like wording: 'write' (-0.79) was learned from developer emails ('I write embedded C', 'writing Node.js code'), while content/writer/blog/seo are all unknown. The model has no notion of 'a role outside the list', only of words it saw.

