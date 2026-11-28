# Google site search before release

| Query | Observed result |
| --- | --- |
| `site:arxiv.org "Certified finite-volume spectrum" "Gu" "Wen"` | Google broadened the quoted query and returned unrelated finite-volume papers. |
| `site:arxiv.org "The lowest Ritz energy is 90.65219544788553"` | The displayed fallback results were unrelated and outside arXiv. No exact passage was located in the reviewed results. |
| `site:github.com "90.65219544788553"` | Google displayed that no matching results were found. |
| `site:arxiv.org Gu Wen "N-type" "curvature response"` | The visible result was a monthly arXiv category listing. |

The original Gu–Wen paper is the direct prior work for the Hamiltonian and curvature operators. The draft cites it and states its own finite-volume results separately. This check covers selected text and one numerical fingerprint in Google's publicly indexed results. It yields neither a similarity percentage nor a verdict on comprehensive priority.

[Original Gu–Wen paper](https://arxiv.org/abs/0907.1203)
