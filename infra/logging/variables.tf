variable "aws_profile" {
  description = "Local AWS CLI profile Terraform uses for credentials."
  type        = string
  default     = "ai-dev"
}

variable "region" {
  description = "Region for Bedrock invocation logging. Must match the Bedrock region (us-east-1)."
  type        = string
  default     = "us-east-1"

  validation {
    condition     = var.region == "us-east-1"
    error_message = "The reviewer's Bedrock calls are pinned to us-east-1."
  }
}

variable "log_retention_days" {
  description = "How long invocation log events are kept in CloudWatch Logs."
  type        = number
  default     = 14
}
