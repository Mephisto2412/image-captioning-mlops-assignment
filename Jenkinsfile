pipeline {
    agent any
    
    environment {
        DOCKER_IMAGE = 'image-captioning-app'
        DOCKER_TAG = "${BUILD_NUMBER}"
        MLFLOW_TRACKING_URI = 'http://localhost:5001'
    }
    
    stages {
        stage('Checkout') {
            steps {
                echo 'Checking out code from repository...'
                checkout scm
            }
        }
        
        stage('Setup Environment') {
            steps {
                echo 'Setting up Python environment...'
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements.txt
                '''
            }
        }
        
        stage('Lint & Code Quality') {
            steps {
                echo 'Running code quality checks...'
                sh '''
                    . venv/bin/activate
                    pip install flake8 pylint
                    flake8 src/ app/ --max-line-length=120 --ignore=E501,W503 || true
                    pylint src/ app/ --disable=C,R || true
                '''
            }
        }
        
        stage('Unit Tests') {
            steps {
                echo 'Running unit tests...'
                sh '''
                    . venv/bin/activate
                    pytest tests/ -v --cov=src --cov=app --cov-report=xml --cov-report=html
                '''
            }
        }
        
        stage('Data Validation') {
            steps {
                echo 'Validating dataset...'
                sh '''
                    . venv/bin/activate
                    python -c "
import os
data_path = 'data/Flickr8k/Images'
if os.path.exists(data_path):
    print(f'Dataset found with {len(os.listdir(data_path))} images')
else:
    print('Warning: Dataset not found')
"
                '''
            }
        }
        
        stage('Train Model') {
            when {
                branch 'main'
            }
            steps {
                echo 'Training model...'
                sh '''
                    . venv/bin/activate
                    python src/train.py --epochs 5 --batch-size 32
                '''
            }
        }
        
        stage('Model Evaluation') {
            when {
                branch 'main'
            }
            steps {
                echo 'Evaluating model...'
                sh '''
                    . venv/bin/activate
                    python src/evaluate.py
                '''
            }
        }
        
        stage('Build Docker Image') {
            steps {
                echo 'Building Docker image...'
                sh """
                    docker build -t ${DOCKER_IMAGE}:${DOCKER_TAG} .
                    docker tag ${DOCKER_IMAGE}:${DOCKER_TAG} ${DOCKER_IMAGE}:latest
                """
            }
        }
        
        stage('Integration Tests') {
            steps {
                echo 'Running integration tests...'
                sh """
                    docker run --rm ${DOCKER_IMAGE}:${DOCKER_TAG} pytest tests/ -v
                """
            }
        }
        
        stage('Push to Registry') {
            when {
                branch 'main'
            }
            steps {
                echo 'Pushing Docker image to registry...'
                sh """
                    # docker login -u \$DOCKER_USERNAME -p \$DOCKER_PASSWORD
                    # docker push ${DOCKER_IMAGE}:${DOCKER_TAG}
                    # docker push ${DOCKER_IMAGE}:latest
                    echo 'Skipping push - configure your registry credentials'
                """
            }
        }
        
        stage('Deploy') {
            when {
                branch 'main'
            }
            steps {
                echo 'Deploying application...'
                sh '''
                    docker-compose down || true
                    docker-compose up -d
                '''
            }
        }
        
        stage('Health Check') {
            steps {
                echo 'Performing health check...'
                sh '''
                    sleep 10
                    curl -f http://localhost:5000/health || echo "Health check failed"
                '''
            }
        }
    }
    
    post {
        always {
            echo 'Cleaning up...'
            sh 'docker system prune -f || true'
        }
        success {
            echo 'Pipeline completed successfully!'
            // emailext subject: "SUCCESS: ${env.JOB_NAME} - Build #${env.BUILD_NUMBER}",
            //          body: "Good news! The build succeeded.",
            //          to: "team@example.com"
        }
        failure {
            echo 'Pipeline failed!'
            // emailext subject: "FAILURE: ${env.JOB_NAME} - Build #${env.BUILD_NUMBER}",
            //          body: "The build failed. Please check Jenkins for details.",
            //          to: "team@example.com"
        }
    }
}