output "documents_bucket_name" {
  description = "Bucket for documents (documents/) and application audit records (audit/)."
  value       = aws_s3_bucket.documents.id
}

output "documents_kms_key_arn" {
  description = "Customer-managed KMS key that encrypts the bucket."
  value       = aws_kms_key.documents.arn
}
