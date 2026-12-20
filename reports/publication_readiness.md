# PreferenceRank publication readiness

December 20, 2026. Prepared for owner review. No GitHub writes, force push, branch/tag deletion, repository visibility change, license addition, model development, training, calibration or held-out access occurred.

## Repository inspection

- Original local main: `[historical commit]`, with three reachable commits (`[historical commit]`, `[historical commit]`, `[historical commit]`) and the existing uncommitted approved milestones. No staged changes, local tags, or additional local branches. Local origin/main: `[historical commit]`.
- Actual remote: existing GitHub repository `vishaaal-singh/preference_rank`. Authenticated read-only GitHub API confirmed private visibility, sole owner collaborator (zero non-owner collaborators), zero forks, zero pull requests and one unprotected main branch. Remote `git ls-remote` confirmed HEAD/main at `<verified old commit SHA>`, no tags or pull-request refs. Actual remote branch has the two historical setup/EDA commits; the local Day 2 commit was not published. There are no observed collaborator-dependent refs. Unknown existing clones or cached objects cannot be ruled out.
- The historical EDA notebook contained two saved row-identifying tables; raw-text rendering was disabled. The sanitized current notebook omits both tables and rendering code. All approved aggregate tables, figures, reports and source remain.

## Private recovery backup

Created a separate local private directory with a Git bundle of all reachable refs, ZIP snapshot of 188 tracked/nonignored working-tree files (including untracked milestones), original Git index, status/ref manifest and recovery instructions. The bundle passed verification, and a temporary clone restored the original HEAD and passed `git fsck --full`. Every archived file was independently SHA-256 checked after restoring. ZIP CRC and manifest verified. All original status entries were preserved; ten additional Windows newline-only status entries appeared in the fresh clone, verified to differ from HEAD only by CRLF/LF normalization. The private location and archive hashes are documented in the private recovery note and excluded from the publication candidate. Ignored datasets, trained artifacts and environments remain in the original repository; they were not duplicated because held-out data must not be accessed. The backup is outside both repositories, contains no Git working tree or remote, and cannot be accidentally staged by either repository.

## Clean publication approach

Prepare a separate repository from sanitized candidate files, with a single root commit on main. This intentionally discards historical commits from the proposed publication history while preserving the approved research, code and historical narrative in PROJECT_LOG.md. Original local repository and backup remain intact. The history-related audit and log in the publication candidate replace historical commit pointers with a private-record placeholder; publication-specific backup paths and exact old lease value are not embedded in the candidate. A `.gitattributes` rule preserves exact file bytes across Git checkouts so frozen SHA-256 checks survive Windows newline conversion. Candidate author uses the verified owner's GitHub noreply identity, configured only for the isolated repository. No remote is configured for the candidate.

## Verification

Original environment: 71/71 tests passed in 7.609 seconds, existing non-failing asyncio/SWIG warnings, `pip check` reported no broken requirements. All 13 frozen source hashes, temperature and calibration configuration hashes, four classical artifact hashes, two transformer weight hashes, two deployment configurations, four pretrained/tokenizer manifest files and original baseline reference hash matched. The full test suite ran against established local dependencies/artifacts without copying them into the candidate. No held-out record was opened or evaluated.

Candidate verification includes exact byte checks of all frozen sources and configurations, committed tree link checks, Python syntax checks, notebook output/header checks, candidate source text and PDF metadata/text scan, PNG metadata checks, credential-shaped and account/path patterns, forbidden data/model/environment file paths and largest blob inspection. Candidate history must contain one commit with no original notebook blob, old commit, remote, tag or old branch ref. A clean checkout must preserve exact frozen bytes. Verification results and final isolated commit identifier are recorded privately after commit; no historical blob is carried into the publishable branch.

## Proposed publication steps (await explicit approval)

The clean root commit has no ancestor in the actual remote main history. A normal fast-forward push would fail, so replacement of **only main** is required. No remote branches or tags are deleted and no visibility change is included. Before any replacement, recheck GitHub branches, collaborator dependencies, protection, visibility and remote head. Stop if the exact approved old main SHA changed. Configure the candidate remote only after approval, then use the explicit expected-head lease. No command below has been executed.

```powershell
# Run from the privately recorded clean candidate directory, after explicit approval.
git status --porcelain
git rev-list --count HEAD
git remote add origin https://github.com/vishaaal-singh/preference_rank.git
git ls-remote --symref origin HEAD refs/heads/* refs/tags/* refs/pull/*
$ExpectedOldMain = '<approved private expected remote SHA>'
$ActualOldMain = (git ls-remote origin refs/heads/main).Split("`t")[0]
if ($ActualOldMain -ne $ExpectedOldMain) { throw 'Remote main changed; stop for review.' }
git push --force-with-lease="refs/heads/main:$ExpectedOldMain" origin HEAD:refs/heads/main
# Verify only after successful authorized push:
git ls-remote --symref origin HEAD refs/heads/main
```

The explicit expected SHA lease protects against concurrent main updates. See [git push documentation](https://git-scm.com/docs/git-push).

## Remaining risks and blockers

- The remote remains private and already contains the historical EDA blob. Replacing main would remove those commits from the default branch's reachable history, but existing clones, forks, cached SHA references or internal pull-request references may retain old objects. No forks or PRs were observed. [GitHub history-cleanup guidance](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) describes coordination and support options; permanent purging cannot be guaranteed. A decision about any deeper cleanup or GitHub Support request is separate from branch replacement.
- Source-code license still requires separate approval. Dataset and trained-artifact redistribution rights remain unverified; all such material remains excluded. A fresh clone requires authorized matching model artifacts for inference.
- The user must explicitly approve the final proposed publication plan before any remote branch replacement. No license, visibility or additional repository metadata changes are part of this plan.

## Verified publication candidate results

- 190 files in the proposed Git tree, including the sanitized notebook, 25-page final report and editable sources, 60 aggregate/screenshot PNG files, source/tests and configuration. 58 Python files parsed and all 96 relative Markdown links resolve. No file exceeded 10 MiB. Largest is aggregate bias_metrics.json (3,478,232 bytes), followed by the final report PDF (3,026,557 bytes) and transformer two-epoch aggregate metrics (1,396,695 bytes).
- No protected-path files except the raw-data directory placeholder. No row-identifying sample/table headers in saved EDA outputs, raw-text display code, private credential-shaped strings, personal path or HPC account indicators detected. Scanned PNG metadata and PDF text/metadata. The original historical notebook blob and original three commit objects were absent from candidate object store. Pattern-based inspection is bounded and cannot prove absence of arbitrary secret formats.
- One root commit on main, no tags, no remote, clean status. `git fsck --full` passed. A temporary clean clone reproduced all committed file bytes and all 13 frozen source hashes plus both frozen configuration/temperature hashes. The only candidate-specific additions/adaptations are byte-preserving `.gitattributes` and privacy-safe history references in the audit, log and readiness report. The original history and private backup remain intact.
- The report-only finalization was included in the same isolated root history, and the final committed tree and checkout were reverified. The exact proposed commit hash and local paths are recorded in the private publication note.
