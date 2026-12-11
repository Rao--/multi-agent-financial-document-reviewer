variable "aws_profile" {
  description = "Local AWS CLI profile Terraform uses for credentials."
  type        = string
  default     = "ai-dev"
}

variable "alert_email" {
  description = "Address that receives budget alerts. Set in terraform.tfvars, which is git-ignored."
  type        = string
}

variable "monthly_limit_usd" {
  description = "Monthly cost limit in USD for the reviewer's AWS account."
  type        = number
  default     = 20
}
