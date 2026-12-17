variable "aws_profile" {
  type    = string
  default = "ai-dev"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image_tag" {
  description = "Tag of the pushed review image, normally the short git commit. Tags are immutable."
  type        = string
}

variable "model_id" {
  description = "US inference profile the task calls."
  type        = string
  default     = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
}

variable "log_retention_days" {
  type    = number
  default = 14
}
