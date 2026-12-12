variable "aws_profile" {
  description = "Local AWS CLI profile Terraform uses for credentials."
  type        = string
  default     = "ai-dev"
}

variable "region" {
  description = "Home region of the trail. Multi-region trails still record every region."
  type        = string
  default     = "us-east-1"
}

variable "trail_name" {
  description = "Name of the CloudTrail trail."
  type        = string
  default     = "fdr-audit"
}

variable "audit_log_retention_days" {
  description = "How long CloudTrail log files stay in the S3 bucket before they expire."
  type        = number
  default     = 365
}
