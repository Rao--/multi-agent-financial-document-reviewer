# Budget cut-off: when fdr-monthly-cost reaches 100% of actual spend, AWS attaches
# the deny policy below to ai-dev-user. The deny blocks Bedrock model calls only.
# Lag: cost data updates a few times a day, so spend can exceed the limit before this runs.

data "aws_caller_identity" "current" {}

locals {
  cutoff_user = "ai-dev-user"
}

# Deny policy the budget action attaches. Created here, attached by AWS Budgets only.
data "aws_iam_policy_document" "bedrock_budget_deny" {
  statement {
    sid       = "DenyBedrockModelCallsWhenBudgetExceeded"
    effect    = "Deny"
    actions   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = ["*"]
  }
}

resource "aws_iam_policy" "bedrock_budget_deny" {
  name        = "fdr-bedrock-budget-deny"
  description = "Attached by the monthly budget action. Denies Bedrock model calls."
  policy      = data.aws_iam_policy_document.bedrock_budget_deny.json
}

# Role the Budgets service assumes to attach the deny policy.
data "aws_iam_policy_document" "budget_action_trust" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["budgets.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

resource "aws_iam_role" "budget_action" {
  name               = "fdr-budget-action"
  assume_role_policy = data.aws_iam_policy_document.budget_action_trust.json
}

# The role may attach or detach the one deny policy, and only on ai-dev-user.
data "aws_iam_policy_document" "budget_action_permissions" {
  statement {
    sid       = "AttachDenyPolicyToOneUserOnly"
    actions   = ["iam:AttachUserPolicy", "iam:DetachUserPolicy"]
    resources = ["arn:aws:iam::${data.aws_caller_identity.current.account_id}:user/${local.cutoff_user}"]

    condition {
      test     = "ArnEquals"
      variable = "iam:PolicyARN"
      values   = [aws_iam_policy.bedrock_budget_deny.arn]
    }
  }
}

resource "aws_iam_role_policy" "budget_action" {
  name   = "attach-deny-policy-to-one-user"
  role   = aws_iam_role.budget_action.id
  policy = data.aws_iam_policy_document.budget_action_permissions.json
}

# The action itself. Automatic approval: the cut-off runs without a person clicking approve.
resource "aws_budgets_budget_action" "cutoff" {
  budget_name        = aws_budgets_budget.monthly_cost.name
  action_type        = "APPLY_IAM_POLICY"
  approval_model     = "AUTOMATIC"
  notification_type  = "ACTUAL"
  execution_role_arn = aws_iam_role.budget_action.arn

  action_threshold {
    action_threshold_type  = "PERCENTAGE"
    action_threshold_value = 100
  }

  definition {
    iam_action_definition {
      policy_arn = aws_iam_policy.bedrock_budget_deny.arn
      users      = [local.cutoff_user]
    }
  }

  subscriber {
    address           = var.alert_email
    subscription_type = "EMAIL"
  }

  depends_on = [aws_iam_role_policy.budget_action]
}
