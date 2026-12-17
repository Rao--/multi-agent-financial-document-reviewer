variable "aws_profile" {
  description = "AWS CLI profile with IAM administration rights. No default: this stack creates roles."
  type        = string
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "github_repository" {
  description = "owner/name of the repository whose workflows may assume these roles."
  type        = string
  default     = "Rao--/multi-agent-financial-document-reviewer"
}

variable "model_id" {
  description = "Foundation model behind the US inference profile the live evaluation may invoke."
  type        = string
  default     = "anthropic.claude-haiku-4-5-20251001-v1:0"
}
