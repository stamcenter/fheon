# Security Policy

## Security levels

FHEON builds with `SECURITY_LEVEL=PERFORMANCE` by default. Those CKKS parameters were chosen for performance and **do not meet a standard security level**. For any use where the confidentiality of the data matters, build FHEON with `-DSECURITY_LEVEL=128` (or `192`, `256`), which follows the homomorphic encryption security standard.

FHEON is research software: it has not been audited, and it protects the confidentiality of the encrypted data under he usual CKKS assumptions only (semi-honest server, no protection of the model itself).

## Supported versions

| Version | Supported |
| :--- | :--- |
| 1.0.x | Yes |
| 0.1.x | No |

## Reporting a vulnerability

Please do not open a public issue for a security vulnerability. Report it privately through GitHub's "Report a vulnerability" button in the Security tab of the repository or email the maintainers of the project. Include a description of the issue, the steps to
reproduce it and the versions affected. We will acknowledge the report and keep you informed of the fix.
