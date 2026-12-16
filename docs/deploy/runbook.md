# Deploy

**Current host: Amplify.** Once per app, set the headers WASM threads need: `aws amplify update-app --app-id <id> --custom-headers file://infra/amplify-headers.yml`. Run `aws login`, then `scripts/deploy-amplify.sh`. The CloudFront steps below need a verified account.

```bash
aws login
scripts/deploy.sh                                        # creates the stack the first time
scripts/verify-deploy.sh https://<distribution>.cloudfront.net
```

This creates one private S3 bucket and one CloudFront distribution (stack `anu-site`) in your configured region. Check the S3 and CloudFront pricing pages, and consider an AWS Budgets alert.

To remove everything after the event:

```bash
aws s3 rm s3://<bucket> --recursive
aws cloudformation delete-stack --stack-name anu-site
```

Not set up yet: automatic deploys from GitHub (OIDC role and workflow).
