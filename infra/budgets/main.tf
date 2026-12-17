provider "aws" {
  region  = "us-east-1"
  profile = var.aws_profile
}

# Monthly cost alarm for the whole account. Budgets only notify; they do not
# stop spending. The cut-off action is a separate step (see ADR-001, phase 2).
resource "aws_budgets_budget" "monthly_cost" {
  name         = "fdr-monthly-cost"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_limit_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  # Warn when actual spend passes 80% of the limit.
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }

  # Warn when forecasted spend for the month passes the full limit.
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}
