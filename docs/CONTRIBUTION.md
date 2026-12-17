# Contribution as guest

Fork the repository and create a pull request if you are finished. 
Please follow the branch and commit conventions stated bellow. 

# Found a bug?
Feel free to open an issue if you encounter a bug or have an idea to make the application better.

Due this is a school project, don't know if I keep this project running afterwards.
I you want to enhance it further, feel free to fork the project and work on it or message me to be a contributor.

# Contribution as a collaborator
For developing a feature, create a branch from main and start developing from there.
After you are finished create a pull request. If this is fine I will merge it.

## Pull Requests

- One branch per feature, one PR per branch. Multiple commits per PR are
  encouraged as long as each commit is one logical step.
- `main` is protected: direct pushes are rejected, the pipeline must be
  green, and every PR is reviewed in its description (what changed
  and why, plus a checklist for CI, tests, and documentation).
- The current CI workflow runs Ruff lint/format checks, the legacy Docker
  integration target, the shared MLflow integration suite and the documentation build for pushes to `develop` and PRs targeting `develop`. There
  is no implemented coverage gate. Tests never load real models or require GPUs;
  see [local checks](setup/local-setup.md#ordinary-checks).

## Branch Convention

Format:
`typ/short-description-in-kebab-case`

| Type       | Content                             | Example                             |
| ---------- | ----------------------------------- | ----------------------------------- |
| `feature/` | New functionality                   | `feature/containerize-app`             |
| `fix/`     | Bugfix                              | `fix/pyproject-datetime-conversion` |
| `docs/`    | Documentation                       | `docs/branch-convention`            |
| `ci/`      | Pipeline                            | `ci/lint-and-test`                  |
| `chore/`   | Cleanup, Configs                    | `chore/pin-ruff-version`            |
| `refactor` | Refactoring without behavior change | `refactor/repository-factory`       |
| `test/`    | Tests                               | `test/range-filter-edge-cases`      |



## Commit Convention

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):

```bash
    <type>(<optional scope>): <description>

    <optional body>
    
    <optional footer>
```

Examples:

    feat(api): add event range filter
    fix(repository): reject end before start
    docs(readme): add container quickstart
    chore(deps): bump ruff to 0.6

The subject line is imperative, English, lowercase, no trailing period, and at most 72 characters. The body explains *what* and *why*, not *how* (the diff already shows *how*).

| Typ	| Purpose	| Example |
| --- | ------- | ------- |
| feat |	new visible functionality |	feat(events): add range filter to GET /api/events |
| fix	| bugfix	| fix(routes): reject naive datetimes with 400 |
| docs	| only documentation	| docs: add branch and commit conventions |
| style	| code formating, withespaces no code change	| style: apply ruff format to app/ |
| refactor	| code change without changing code beaviour	| refactor(repository): extract connection helper |
| perf	| performance	| perf(repository): index events by (start, end) |
| test	| add, update or fix tests	| test(events): cover update with end <= start |
| build	| build-system, dependencies | build: pin psycopg to 3.2 |
| ci	| CI-Konfiguration | ci: add ruff format check to pipeline |
| chore	| maintenance, tooling — no production change | chore: bump ruff to 0.6.9 |
| revert	| revert previous commit | revert: feat(events): add range filter |


### Commit Message Template
If a commit message template is needed this one could be copied.
Instructions on how to add the template are at the bottom of the template.
The first line is empty and is part of the template.

# |<----  max 50 chars for the subject line  ---->|


# |<----  body: max 72 chars per line, wrap here                   ---->|
#
#
# |<----  max 50 chars for the subject line  ---->|
# <type>(<scope>): <subject — imperative, English, max 50 chars>
#
# TYPE — pick exactly one:
#   feat      new feature (user-visible)
#   fix       bug fix
#   docs      documentation only
#   style     formatting, whitespace — no code change
#   refactor  code change that neither fixes a bug nor adds a feature
#   perf      performance improvement
#   test      adding or fixing tests
#   build     build system, dependencies
#   ci        CI configuration (.gitlab-ci.yml)
#   chore     maintenance, tooling — no production code change
#   revert    revert a previous commit
#
# SCOPE (optional) — area of the codebase, in parentheses:
#   (routes) (repository) (models)
#   (config) (metrics) (docker) (ci) (docs)
#
# SUBJECT rules:
#   - imperative mood ("Add", not "Added" / "Adds")
#   - no period at the end
#   - lowercase first letter, unless a proper noun
#   - English
#
# BREAKING CHANGE — append '!' after type/scope:
#   feat(api)!: drop /api/event singular routes
#   ...and/or add a 'BREAKING CHANGE:' footer in the body.
#
# -----------------------------------------------------------------------
# BODY (optional): WHAT and WHY, not HOW. Wrap lines at 72 characters.
# |<----  body: max 72 chars per line, wrap here                   ---->|
#
# - Explain motivation and contrast with previous behaviour
# - Mention trade-offs and side effects
# - Separate header and body with one blank line
#
# -----------------------------------------------------------------------
# FOOTER (optional):
#   Refs: #123
#   BREAKING CHANGE: describe what broke and how to migrate
#
# -----------------------------------------------------------------------
# Lines starting with '#' are ignored by git leave them, 
# no need to clean up.
#
# Activation of this template:
#   1. Save content e.g.:  
#       `cp .gitmessage ~/.gitmessage`
#   2. Global activation:  
#      `git config --global commit.template ~/.gitmessage`
#   After that 'git commit' (without -m) 
#   opens the editor with this template