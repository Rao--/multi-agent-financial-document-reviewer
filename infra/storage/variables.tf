variable "aws_profile" {
  description = "Local AWS CLI profile Terraform uses for credentials."
  type        = string
  default     = "ai-dev"
}

variable "region" {
  description = "Region of the buckets and the KMS key."
  type        = string
  default     = "us-east-1"
}

variable "noncurrent_version_retention_days" {
  description = "How long overwritten or deleted document versions are kept before they expire."
  type        = number
  default     = 30
}

variable "audit_record_retention_days" {
  description = "Object Lock default retention for audit records. Governance mode: normal users cannot delete or overwrite records until it ends."
  type        = number
  default     = 60
}
