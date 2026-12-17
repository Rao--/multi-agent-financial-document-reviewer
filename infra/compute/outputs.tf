output "repository_url" {
  value = aws_ecr_repository.review.repository_url
}

output "cluster_name" {
  value = aws_ecs_cluster.review.name
}

output "task_definition" {
  value = aws_ecs_task_definition.review.family
}

output "subnet_ids" {
  value = aws_subnet.public[*].id
}

output "security_group_id" {
  value = aws_security_group.task.id
}
