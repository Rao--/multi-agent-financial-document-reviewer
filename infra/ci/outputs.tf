output "deploy_role_arn" {
  description = "Set as the repository variable AWS_DEPLOY_ROLE_ARN."
  value       = aws_iam_role.deploy.arn
}

output "live_eval_role_arn" {
  description = "Set as the repository variable AWS_LIVE_EVAL_ROLE_ARN."
  value       = aws_iam_role.live_eval.arn
}
