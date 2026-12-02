# Contributing to FHEON

Thank you for your interest in FHEON. Bug reports, questions and pull requests are welcome.

## Reporting issues

Open an issue on GitHub with:

* what you ran (the program and its arguments, or a small code sample),
* what happened (the full error output) and what you expected,
* your environment: OS, compiler, CMake and OpenFHE versions, and the CMake options of your build
  (`MODE`, `SECURITY_LEVEL`, ...).

Please report security vulnerabilities privately (see [SECURITY.md](SECURITY.md)), not in a public issue.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep the change focused: one fix or feature per pull request.
3. Follow the style of the surrounding code (C++17, 4-space indentation, everything in `namespace fheon`, public
   headers in `include/fheon/`, sources in `src/`).
4. Build without warnings: `cmake -S . -B build -DFHEON_WERROR=ON && cmake --build build --parallel`.
5. Run the examples your change affects, for instance `./build/LeNet5 --test-size 10` and
   `./build/ResNet20Diagonal --test-size 2`, and check that their predictions do not change.
6. Describe what changed and why in the pull request, and add an entry under a new version in `CHANGELOG.md` for
   user-visible changes.

By contributing, you agree that your contributions are licensed under the MIT License of the project.
