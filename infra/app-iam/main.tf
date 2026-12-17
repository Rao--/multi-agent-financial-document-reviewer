# Roles for the batch review task.  Apply with an administrator profile: the
# developer user is deliberately not able to create or change these roles.
provider "aws" {
  region  = var.region
  profile = var.aws_profile
}

data "aws_caller_identity" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id

  inference_profile_arn = "arn:aws:bedrock:${var.region}:${local.account_id}:inference-profile/us.${var.model_id}"
  # The US profile can route to any of these regions.
  foundation_model_arns = [
    for region in ["us-east-1", "us-east-2", "us-west-2"] :
    "arn:aws:bedrock:${region}::foundation-model/${var.model_id}"
  ]

  documents_bucket_arn = "arn:aws:s3:::fdr-documents-${local.account_id}"
  audit_bucket_arn     = "arn:aws:s3:::fdr-audit-records-${local.account_id}"

  # Names shared with infra/compute.
  repository_arn = "arn:aws:ecr:${var.region}:${local.account_id}:repository/fdr-review"
  log_group_arn  = "arn:aws:logs:${var.region}:${local.account_id}:log-group:/ecs/fdr-review"
}

data "aws_iam_policy_document" "ecs_tasks_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

data "aws_iam_policy_document" "task" {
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

  statement {
    sid       = "ListInbox"
    actions   = ["s3:ListBucket"]
    resources = [local.documents_bucket_arn]

    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["inbox/*"]
    }
  }

  statement {
    sid       = "ReadInbox"
    actions   = ["s3:GetObject"]
    resources = ["${local.documents_bucket_arn}/inbox/*"]
  }

  # GetObject lets an upload retry compare what is already stored.  No delete.
  statement {
    sid     = "WriteRunOutputs"
    actions = ["s3:PutObject", "s3:GetObject"]
    resources = [
      "${local.documents_bucket_arn}/documents/*",
      "${local.audit_bucket_arn}/audit/*",
    ]
  }

  statement {
    sid       = "UseDocumentKey"
    actions   = ["kms:GenerateDataKey", "kms:Decrypt"]
    resources = ["arn:aws:kms:${var.region}:${local.account_id}:key/*"]

    # Matched by alias so the policy survives a destroy and redeploy of the key.
    condition {
      test     = "ForAnyValue:StringEquals"
      variable = "kms:ResourceAliases"
      values   = ["alias/fdr-documents"]
    }
  }
}

data "aws_iam_policy_document" "execution" {
  statement {
    sid       = "RegistryLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }

  statement {
    sid = "PullReviewImage"
    actions = [
      "ecr:BatchCheckLayerAvailability",
      "ecr:BatchGetImage",
      "ecr:GetDownloadUrlForLayer",
    ]
    resources = [local.repository_arn]
  }

  statement {
    sid       = "WriteTaskLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${local.log_group_arn}:*"]
  }
}

resource "aws_iam_role" "task" {
  name               = "fdr-app-task"
  description        = "What the review application itself may do."
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust.json
}

resource "aws_iam_role_policy" "task" {
  name   = "fdr-app-task"
  role   = aws_iam_role.task.id
  policy = data.aws_iam_policy_document.task.json
}

resource "aws_iam_role" "execution" {
  name               = "fdr-app-execution"
  description        = "What ECS needs to start the review task."
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust.json
}

resource "aws_iam_role_policy" "execution" {
  name   = "fdr-app-execution"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution.json
}
