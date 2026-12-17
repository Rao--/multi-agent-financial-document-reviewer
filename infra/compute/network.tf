# A small network of its own.  Public subnets and no NAT until VPC endpoints
# arrive (ADR-001 Phase 4, step f).  Nothing can connect in.
data "aws_availability_zones" "available" {
  state = "available"
}

resource "aws_vpc" "review" {
  cidr_block           = "10.20.0.0/24"
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = { Name = "fdr-review" }
}

resource "aws_subnet" "public" {
  count             = 2
  vpc_id            = aws_vpc.review.id
  cidr_block        = cidrsubnet(aws_vpc.review.cidr_block, 2, count.index)
  availability_zone = data.aws_availability_zones.available.names[count.index]

  tags = { Name = "fdr-review-public-${count.index}" }
}

resource "aws_internet_gateway" "review" {
  vpc_id = aws_vpc.review.id

  tags = { Name = "fdr-review" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.review.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.review.id
  }

  tags = { Name = "fdr-review-public" }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_security_group" "task" {
  name        = "fdr-review-task"
  description = "Review task: no inbound, HTTPS outbound only"
  vpc_id      = aws_vpc.review.id

  egress {
    description = "HTTPS to AWS services"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}
