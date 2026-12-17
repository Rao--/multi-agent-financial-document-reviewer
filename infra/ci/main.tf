# Lets GitHub Actions sign in to AWS with short-lived credentials, with no keys stored
# in GitHub.  Apply with an administrator profile: this stack creates roles.
provider "aws" {
  region  = var.region
  profile = var.aws_profile
}

data "aws_caller_identity" "current" {}

locals {
  account_id            = data.aws_caller_identity.current.account_id
  repository_arn        = "arn:aws:ecr:${var.region}:${local.account_id}:repository/fdr-review"
  inference_profile_arn = "arn:aws:bedrock:${var.region}:${local.account_id}:inference-profile/us.${var.model_id}"
  foundation_model_arns = [
    for region in ["us-east-1", "us-east-2", "us-west-2"] :
    "arn:aws:bedrock:${region}::foundation-model/${var.model_id}"
  ]
  oidc_host = "token.actions.githubusercontent.com"
}

# One provider per account.  If the account already has one for GitHub, import it
# instead of creating a second.
resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://${local.oidc_host}"
  client_id_list = ["sts.amazonaws.com"]
}

# A role may be assumed only by this repository, and only from the named context.
data "aws_iam_policy_document" "deploy_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:sub"
      values   = ["${var.github_subject_prefix}:ref:refs/heads/main"]
    }
  }
}

data "aws_iam_policy_document" "live_eval_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:aud"
      values   = ["sts.amazonaws.com"]
    }

    # Only a run that passed the approval step of the live-eval environment.
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_host}:sub"
      values   = ["${var.github_subject_prefix}:environment:live-eval"]
    }
  }
}

data "aws_iam_policy_document" "deploy" {
  statement {
    sid       = "RegistryLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PushReviewImage"
    # The image builder reads the manifest while pushing, so the two read actions
    # are needed; all of it is limited to this one repository.
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:CompleteLayerUpload",
      "ecr:DescribeImages",
      "ecr:GetDownloadUrlForLayer",
      "ecr:InitiateLayerUpload",
      "ecr:PutImage",
      "ecr:UploadLayerPart",
    ]
    resources = [local.repository_arn]
  }
}

data "aws_iam_policy_document" "live_eval" {
  statement {
    sid       = "InvokeThroughUsProfile"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.inference_profile_arn]
  }

  statement {
    sid       = "InvokeModelOnlyViaThatProfile"
    actions   = ["bedrock:InvokeModel"]
    resources = local.foundation_model_arns

    condition {
      test     = "StringEquals"
      variable = "bedrock:InferenceProfileArn"
      values   = [local.inference_profile_arn]
    }
  }
}

resource "aws_iam_role" "deploy" {
  name                 = "fdr-ci-deploy"
  description          = "GitHub Actions on main: push the review image."
  assume_role_policy   = data.aws_iam_policy_document.deploy_trust.json
  max_session_duration = 3600
}

resource "aws_iam_role_policy" "deploy" {
  name   = "fdr-ci-deploy"
  role   = aws_iam_role.deploy.id
  policy = data.aws_iam_policy_document.deploy.json
}

resource "aws_iam_role" "live_eval" {
  name                 = "fdr-ci-live-eval"
  description          = "GitHub Actions, approved runs only: call Bedrock for the live evaluation."
  assume_role_policy   = data.aws_iam_policy_document.live_eval_trust.json
  max_session_duration = 3600
}

resource "aws_iam_role_policy" "live_eval" {
  name   = "fdr-ci-live-eval"
  role   = aws_iam_role.live_eval.id
  policy = data.aws_iam_policy_document.live_eval.json
}
