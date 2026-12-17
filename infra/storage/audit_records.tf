# Application audit records. Object Lock in governance mode: normal users cannot
# delete or overwrite a record until its retention ends. Principals with
# s3:BypassGovernanceRetention can still remove records, which keeps stack destroy possible.
resource "aws_s3_bucket" "audit_records" {
  bucket              = "fdr-audit-records-${local.account_id}"
  force_destroy       = false
  object_lock_enabled = true
}

resource "aws_s3_bucket_public_access_block" "audit_records" {
  bucket                  = aws_s3_bucket.audit_records.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "audit_records" {
  bucket = aws_s3_bucket.audit_records.id

  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

# Object Lock requires versioning.
resource "aws_s3_bucket_versioning" "audit_records" {
  bucket = aws_s3_bucket.audit_records.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_object_lock_configuration" "audit_records" {
  bucket = aws_s3_bucket.audit_records.id

  rule {
    default_retention {
      mode = "GOVERNANCE"
      days = var.audit_record_retention_days
    }
  }

  depends_on = [aws_s3_bucket_versioning.audit_records]
}

resource "aws_s3_bucket_server_side_encryption_configuration" "audit_records" {
  bucket = aws_s3_bucket.audit_records.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.documents.arn
    }
    bucket_key_enabled = true
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "audit_records" {
  bucket = aws_s3_bucket.audit_records.id

  depends_on = [aws_s3_bucket_versioning.audit_records]

  rule {
    id     = "abort-incomplete-uploads"
    status = "Enabled"

    filter {}

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}

data "aws_iam_policy_document" "audit_records_bucket" {
  statement {
    sid       = "DenyInsecureTransport"
    effect    = "Deny"
    actions   = ["s3:*"]
    resources = [aws_s3_bucket.audit_records.arn, "${aws_s3_bucket.audit_records.arn}/*"]

    principals {
      type        = "*"
      identifiers = ["*"]
    }

    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }

  # A delete without a version ID only adds a delete marker, which Object Lock
  # does not block and which would hide a record.  Version deletes are a separate
  # action and stay governed by Object Lock.
  statement {
    sid       = "DenyDeleteMarker"
    effect    = "Deny"
    actions   = ["s3:DeleteObject"]
    resources = ["${aws_s3_bucket.audit_records.arn}/*"]

    principals {
      type        = "*"
      identifiers = ["*"]
    }
  }

  # Writes must be conditional creates, so an existing key cannot gain a new
  # current version.  Multipart part uploads cannot send the header and are exempt.
  statement {
    sid       = "DenyUnconditionalWrite"
    effect    = "Deny"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.audit_records.arn}/*"]

    principals {
      type        = "*"
      identifiers = ["*"]
    }

    condition {
      test     = "Null"
      variable = "s3:if-none-match"
      values   = ["true"]
    }

    condition {
      test     = "Bool"
      variable = "s3:ObjectCreationOperation"
      values   = ["true"]
    }
  }
}

resource "aws_s3_bucket_policy" "audit_records" {
  bucket = aws_s3_bucket.audit_records.id
  policy = data.aws_iam_policy_document.audit_records_bucket.json

  depends_on = [aws_s3_bucket_public_access_block.audit_records]
}
