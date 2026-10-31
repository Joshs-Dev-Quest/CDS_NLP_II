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

For using the `.gitmessage` as template in this project:  
`git config commit.template .gitmessage`  
Use it globally:  
`git config --global commit.template .gitmessage`  

## Pull Requests

- One branch per feature, one PR per branch. Multiple commits per PR are
  encouraged as long as each commit is one logical step.
- `main` is protected: direct pushes are rejected, the pipeline must be
  green, and every PR is reviewed in its description (what changed
  and why, plus a checklist for CI, tests, and documentation).
- The pipeline blocks the merge if lint, tests, or the coverage gate fail. (not implemented yet)

## Branch Convention

Format:
`typ/short-description-in-kebab-case`

| Type       | Content                             | Example                             |
| ---------- | ----------------------------------- | ----------------------------------- |
| `feat/`    | New functionality                   | `feat/containerize-app`             |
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
