variable "aws_profile" {
  type    = string
  default = "ai-dev"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "alert_email" {
  description = "Where failed-run and Bedrock-error alerts go. Set in the git-ignored terraform.tfvars."
  type        = string
}

variable "model_id" {
  description = "Inference profile ID that Bedrock reports its metrics under."
  type        = string
  default     = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
}
