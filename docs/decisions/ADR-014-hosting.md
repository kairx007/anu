# Hosting: AWS Amplify for now

On 2026-12-16 CloudFormation could not create a CloudFront distribution (the account is not verified for CloudFront), so the app is hosted on Amplify (`scripts/deploy-amplify.sh`). `infra/static-site.yaml` stays for use after verification; it has never been deployed successfully.

The `dawa-saathi-web` Amplify app (domain `dawasaathi.kairx.dev`) was deleted to free the account's only Amplify slot.

## Measured on the live URL (laptop, headless Chrome, not a phone)

| Network | Ready, 5 runs (s) | Median |
|---|---|---|
| Slow 4G | 13.4, 6.3, 4.1, 3.7, 3.6 | 4.1 |
| 3G | 12.3, 12.3, 12.3, 12.2, 13.2 | 12.3 |

First load over the wire: 385.6 KB. The slow first Slow 4G runs were probably an edge cache that had not been filled yet; not confirmed.
