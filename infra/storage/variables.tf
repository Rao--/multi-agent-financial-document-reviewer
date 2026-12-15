variable "aws_profile" {
  description = "Local AWS CLI profile Terraform uses for credentials."
  type        = string
  default     = "ai-dev"
}

variable "region" {
  description = "Region of the document and audit bucket and its KMS key."
  type        = string
  default     = "us-east-1"
}

variable "noncurrent_version_retention_days" {
  description = "How long overwritten or deleted object versions are kept before they expire."
  type        = number
  default     = 30
}

variable "audit_record_retention_days" {
  description = "How long application audit records under audit/ stay before they expire. Matches the CloudTrail retention."
  type        = number
  default     = 365
}
