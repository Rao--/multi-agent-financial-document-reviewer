variable "aws_profile" {
  description = "AWS CLI profile with IAM administration rights. No default: this stack creates roles."
  type        = string
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "github_subject_prefix" {
  description = <<-EOT
    Start of the subject (sub) claim in this repository's GitHub OIDC token. Copy it from
    the repository's Settings, Actions, OIDC page. Repositories created after July 2026
    use immutable claims, which carry numeric owner and repository IDs, so a plain
    repo:owner/name prefix never matches.
  EOT
  type        = string
  default     = "repo:Rao--@7961018/multi-agent-financial-document-reviewer@1352022523"
}

variable "model_id" {
  description = "Foundation model behind the US inference profile the live evaluation may invoke."
  type        = string
  default     = "anthropic.claude-haiku-4-5-20251001-v1:0"
}
