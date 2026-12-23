# Contributing

Thank you for helping. [AGENTS.md](AGENTS.md) holds the rules for every change,
whether a person or a coding agent writes it: contribution policy, setup,
tests, coding style and the safety contracts. Read it first.

1. Set up the checkout as described under "Development workflow" in
   [AGENTS.md](AGENTS.md).
2. Work on a branch, and sign off your commits (`git commit -s`; the
   pre-commit hook adds the line for you).
3. Run the tests and `.venv/bin/pre-commit run --all-files`. Both are offline
   and never contact a node.
4. Open a pull request and fill in its template.
