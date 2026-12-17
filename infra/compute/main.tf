# Image repository, cluster and task definition for the batch review.  There is
# no service and no schedule: nothing runs until a task is started.
provider "aws" {
  region  = var.region
  profile = var.aws_profile
}

data "aws_caller_identity" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  # Roles come from infra/app-iam, referenced by name.
  task_role_arn      = "arn:aws:iam::${local.account_id}:role/fdr-app-task"
  execution_role_arn = "arn:aws:iam::${local.account_id}:role/fdr-app-execution"
}

resource "aws_ecr_repository" "review" {
  name                 = "fdr-review"
  image_tag_mutability = "IMMUTABLE"
  # Images are rebuilt from source, so destroying the stack may drop them.
  force_delete = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "review" {
  repository = aws_ecr_repository.review.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last five images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 5 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "review" {
  name              = "/ecs/fdr-review"
  retention_in_days = var.log_retention_days
}

resource "aws_ecs_cluster" "review" {
  name = "fdr-review"
}

resource "aws_ecs_task_definition" "review" {
  family                   = "fdr-review"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  task_role_arn            = local.task_role_arn
  execution_role_arn       = local.execution_role_arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "ARM64"
  }

  container_definitions = jsonencode([{
    name      = "review"
    image     = "${aws_ecr_repository.review.repository_url}:${var.image_tag}"
    essential = true
    user      = "10001"
    environment = [
      { name = "FINANCIAL_REVIEWER_MODEL_PROVIDER", value = "bedrock" },
      { name = "FINANCIAL_REVIEWER_BEDROCK_MODEL_ID", value = var.model_id },
      { name = "FINANCIAL_REVIEWER_BEDROCK_ALLOWED_MODEL_IDS", value = var.model_id },
      { name = "FINANCIAL_REVIEWER_STORAGE_BACKEND", value = "s3" },
      { name = "FINANCIAL_REVIEWER_DOCUMENTS_BUCKET", value = "fdr-documents-${local.account_id}" },
      { name = "FINANCIAL_REVIEWER_AUDIT_BUCKET", value = "fdr-audit-records-${local.account_id}" },
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.review.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "review"
      }
    }
  }])
}
