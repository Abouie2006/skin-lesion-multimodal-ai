# Security Policy

## Supported Version

| Branch | Supported |
| :--- | :--- |
| `main` | Yes |

## Security & Data Hygiene Standards

- **Zero Secrets Policy:** No API keys, OAuth tokens, passwords, or `.env` files are stored in this repository.
- **Zero Patient PII:** This project uses only the de-identified public **HAM10000** dermatoscopic benchmark (Tschandl et al., *Scientific Data*, 2018). No private patient records are included.
- **Non-Clinical Scope:** This application is an educational and research portfolio demo. It must **not** be deployed for clinical diagnosis, patient triage, or treatment decisions.
- **Protected Branch:** The `main` branch enforces deletion restrictions, force-push blocking, and Code Owner review (`@Abouie2006`).

## Reporting Security Issues or Copyright Violations

If you discover a security vulnerability or unauthorized redistribution/plagiarism of this work:

1. Do **not** open a public issue containing sensitive details or exploit payloads.
2. Enable/use **Private Vulnerability Reporting** under the **Security** tab of this repository, or contact the sole maintainer directly via GitHub: **https://github.com/Abouie2006**.
3. Unauthorized copying, cloning for redistribution, or claiming authorship violates the repository's [All Rights Reserved License](LICENSE) and will be reported under the [GitHub DMCA Takedown Policy](https://docs.github.com/en/site-policy/content-removal-policies/dmca-takedown-policy).
