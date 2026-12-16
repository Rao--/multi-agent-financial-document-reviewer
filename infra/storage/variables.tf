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

variable "document_retention_days" {
  description = "How long an uploaded document stays current before it expires. Synthetic test data only."
  type        = number
  default     = 7
}

variable "noncurrent_version_retention_days" {
  description = "How long an expired or replaced document version is kept after that."
  type        = number
  default     = 1
}

variable "audit_record_retention_days" {
  description = "Object Lock default retention for audit records. Governance mode: normal users cannot delete or overwrite records until it ends. Set from the real retention policy in a real project."
  type        = number
  default     = 7
}
