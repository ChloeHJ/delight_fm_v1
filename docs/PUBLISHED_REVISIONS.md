# Recorded model publication revisions

These immutable revisions come from local upload receipts. They describe completed
uploads, not the current unuploaded documentation edits. No live Hub query was made.

| Model repository | Last recorded revision |
|---|---|
| `chloehlee/delight-fm` | `8ca6ea33d64f7c497180832a57e149b0e9439529` |
| `chloehlee/delight-fm-epi-colon` | `b81b48fbea7bef5e216db1b3588099b795e50b19` |
| `chloehlee/delight-fm-epi-colon-age` | `b7451ee9e84bd2a03d9946ece992f7d64a50b571` |
| `chloehlee/delight-fm-epi-ileum` | `12357f22bcd2b87029a74aefb44b0aa6fd38cabb` |
| `chloehlee/delight-fm-epi-ileum-age` | `26e91ca5a6111f24b6938edc6c1b110a42f1f910` |
| `chloehlee/delight-fm-immune` | `318f406cabb56ab1a2b1ba9dc042b2ebbc57a9d5` |
| `chloehlee/delight-fm-immune-age` | `86d06391a52ee0bbb87fb099a476b745a8d12d30` |
| `chloehlee/delight-fm-stromal` | `ad3f53878116120c85eb0d0960567997589976ad` |
| `chloehlee/delight-fm-stromal-age` | `b22bd092733245b571ad9db09474a114bb36bf51` |
| `chloehlee/delight-fm-age` | Staged; no uploaded revision recorded |

The training dataset repository is `chloehlee/delight_fm_v1-data`. Pin its commit
when downloading. The external dataset target is `chloehlee/delight-fm-external-taurus`;
it is staged locally and its revision is unset. The new model/dataset revisions belong
in `external_validation/config/model_manifest.json` and `dataset_manifest.json` after
publication. Also set the dataset revision in the merged age model package at
`config/dataset_manifest.json` before publishing that model notebook.
