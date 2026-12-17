# Alerts and metrics for the batch review.  Needs infra/compute: the log group and
# cluster it watches belong to that stack, so destroy this stack first.
provider "aws" {
  region  = var.region
  profile = var.aws_profile
}

data "aws_caller_identity" "current" {}

locals {
  account_id   = data.aws_caller_identity.current.account_id
  cluster_arn  = "arn:aws:ecs:${var.region}:${local.account_id}:cluster/fdr-review"
  log_group    = "/ecs/fdr-review"
  rule_name    = "fdr-review-task-failed"
  rule_arn     = "arn:aws:events:${var.region}:${local.account_id}:rule/${local.rule_name}"
  alerts_topic = "fdr-alerts"
}

# Alerts carry only task IDs, exit codes and counts, so the topic is not encrypted:
# EventBridge cannot publish to a topic that uses the AWS-managed SNS key.
resource "aws_sns_topic" "alerts" {
  name = local.alerts_topic
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

data "aws_iam_policy_document" "alerts_topic" {
  statement {
    sid       = "EventBridgeMayPublishFailedRunAlerts"
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.alerts.arn]

    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }

    condition {
      test     = "ArnEquals"
      variable = "aws:SourceArn"
      values   = [local.rule_arn]
    }
  }

  statement {
    sid       = "CloudWatchAlarmsMayPublish"
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.alerts.arn]

    principals {
      type        = "Service"
      identifiers = ["cloudwatch.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

resource "aws_sns_topic_policy" "alerts" {
  arn    = aws_sns_topic.alerts.arn
  policy = data.aws_iam_policy_document.alerts_topic.json
}

# A task that stopped with a non-zero exit code, or that never started
# (image pull, role or network error).  A task stopped by hand also alerts.
resource "aws_cloudwatch_event_rule" "task_failed" {
  name        = local.rule_name
  description = "Review task stopped abnormally"

  event_pattern = jsonencode({
    source        = ["aws.ecs"]
    "detail-type" = ["ECS Task State Change"]
    detail = {
      clusterArn = [local.cluster_arn]
      lastStatus = ["STOPPED"]
      "$or" = [
        { containers = { exitCode = [{ "anything-but" = [0] }] } },
        { stopCode = [{ "anything-but" = ["EssentialContainerExited"] }] },
      ]
    }
  })
}

resource "aws_cloudwatch_event_target" "task_failed" {
  rule = aws_cloudwatch_event_rule.task_failed.name
  arn  = aws_sns_topic.alerts.arn

  input_transformer {
    input_paths = {
      task   = "$.detail.taskArn"
      code   = "$.detail.stopCode"
      reason = "$.detail.stoppedReason"
      exit   = "$.detail.containers[0].exitCode"
    }
    input_template = "\"Review task stopped abnormally. Task: <task>. Stop code: <code>. Reason: <reason>. Exit code: <exit>. Exit 1 means a bad batch, 2 bad configuration, 3 results not stored.\""
  }

  depends_on = [aws_sns_topic_policy.alerts]
}

# Review outcomes, counted from the one result line each task prints.
resource "aws_cloudwatch_log_metric_filter" "released" {
  name           = "fdr-reviews-released"
  log_group_name = local.log_group
  pattern        = "{ $.status = \"released\" }"

  metric_transformation {
    name          = "ReviewsReleased"
    namespace     = "FdrReview"
    value         = "1"
    default_value = "0"
    unit          = "Count"
  }
}

resource "aws_cloudwatch_log_metric_filter" "human_review" {
  name           = "fdr-reviews-human-review"
  log_group_name = local.log_group
  pattern        = "{ $.status = \"human_review\" }"

  metric_transformation {
    name          = "ReviewsHumanReview"
    namespace     = "FdrReview"
    value         = "1"
    default_value = "0"
    unit          = "Count"
  }
}

# Any Bedrock error or throttle in five minutes.  No data counts as healthy.
resource "aws_cloudwatch_metric_alarm" "bedrock_errors" {
  alarm_name          = "fdr-bedrock-errors"
  alarm_description   = "Bedrock returned errors or throttled the review model"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = 1
  evaluation_periods  = 1
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alerts.arn]

  metric_query {
    id          = "total"
    expression  = "FILL(client, 0) + FILL(server, 0) + FILL(throttled, 0)"
    label       = "Errors and throttles"
    return_data = true
  }

  dynamic "metric_query" {
    for_each = {
      client    = "InvocationClientErrors"
      server    = "InvocationServerErrors"
      throttled = "InvocationThrottles"
    }

    content {
      id = metric_query.key

      metric {
        namespace   = "AWS/Bedrock"
        metric_name = metric_query.value
        period      = 300
        stat        = "Sum"
        dimensions  = { ModelId = var.model_id }
      }
    }
  }

  depends_on = [aws_sns_topic_policy.alerts]
}

resource "aws_cloudwatch_dashboard" "review" {
  dashboard_name = "fdr-review"

  dashboard_body = jsonencode({
    widgets = [
      {
        type = "metric", x = 0, y = 0, width = 12, height = 6
        properties = {
          title  = "Reviews by outcome"
          region = var.region
          stat   = "Sum"
          period = 3600
          metrics = [
            ["FdrReview", "ReviewsReleased"],
            ["FdrReview", "ReviewsHumanReview"],
          ]
        }
      },
      {
        type = "metric", x = 12, y = 0, width = 12, height = 6
        properties = {
          title  = "Bedrock calls and errors"
          region = var.region
          stat   = "Sum"
          period = 3600
          metrics = [
            ["AWS/Bedrock", "Invocations", "ModelId", var.model_id],
            ["AWS/Bedrock", "InvocationClientErrors", "ModelId", var.model_id],
            ["AWS/Bedrock", "InvocationServerErrors", "ModelId", var.model_id],
            ["AWS/Bedrock", "InvocationThrottles", "ModelId", var.model_id],
          ]
        }
      },
      {
        type = "metric", x = 0, y = 6, width = 12, height = 6
        properties = {
          title  = "Bedrock tokens"
          region = var.region
          stat   = "Sum"
          period = 3600
          metrics = [
            ["AWS/Bedrock", "InputTokenCount", "ModelId", var.model_id],
            ["AWS/Bedrock", "OutputTokenCount", "ModelId", var.model_id],
          ]
        }
      },
      {
        type = "log", x = 12, y = 6, width = 12, height = 6
        properties = {
          title  = "Latest review results"
          region = var.region
          view   = "table"
          query  = "SOURCE '${local.log_group}' | fields @timestamp, status, final_reason_code, run_id | filter ispresent(status) | sort @timestamp desc | limit 20"
        }
      },
    ]
  })
}
