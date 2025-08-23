import asyncio
import aiohttp
import time
import statistics
import json
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PerformanceTester:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
        self.results = {}
    
    async def test_health_endpoint(self, session):
        """Test health check endpoint"""
        start_time = time.time()
        
        try:
            async with session.get(f"{self.base_url}/api/health") as response:
                await response.json()
                response_time = time.time() - start_time
                return response.status == 200, response_time
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return False, time.time() - start_time
    
    async def test_processing_endpoint(self, session, texts):
        """Test text processing endpoint"""
        start_time = time.time()
        
        payload = {
            "texts": texts,
            "include_sentiment": True,
            "include_topics": False  # Skip topics for performance
        }
        
        try:
            async with session.post(
                f"{self.base_url}/api/process",
                json=payload
            ) as response:
                result = await response.json()
                response_time = time.time() - start_time
                
                if response.status == 200:
                    return True, response_time, len(result.get('results', []))
                else:
                    return False, response_time, 0
                    
        except Exception as e:
            logger.error(f"Processing test failed: {str(e)}")
            return False, time.time() - start_time, 0
    
    async def test_concurrent_processing(self, num_concurrent=10, texts_per_request=5):
        """Test concurrent processing capability"""
        logger.info(f"Testing concurrent processing: {num_concurrent} concurrent requests")
        
        # Sample texts for testing
        sample_texts = [
            "Breaking news: Government announces new economic policy affecting businesses nationwide.",
            "Technology giant releases innovative AI software that could revolutionize the industry.",
            "Local sports team wins championship in exciting overtime victory against rivals.",
            "Medical researchers discover breakthrough treatment for rare disease affecting children.",
            "Entertainment industry celebrates record-breaking box office numbers this quarter."
        ] * texts_per_request
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            
            for i in range(num_concurrent):
                task = self.test_processing_endpoint(session, sample_texts)
                tasks.append(task)
            
            start_time = time.time()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            total_time = time.time() - start_time
            
            # Process results
            successful = 0
            failed = 0
            response_times = []
            total_processed = 0
            
            for result in results:
                if isinstance(result, Exception):
                    failed += 1
                    logger.error(f"Concurrent test exception: {result}")
                else:
                    success, response_time, processed_count = result
                    if success:
                        successful += 1
                        response_times.append(response_time)
                        total_processed += processed_count
                    else:
                        failed += 1
            
            # Calculate metrics
            if response_times:
                avg_response_time = statistics.mean(response_times)
                min_response_time = min(response_times)
                max_response_time = max(response_times)
                throughput = total_processed / total_time if total_time > 0 else 0
            else:
                avg_response_time = min_response_time = max_response_time = throughput = 0
            
            return {
                'concurrent_requests': num_concurrent,
                'successful': successful,
                'failed': failed,
                'total_time': total_time,
                'avg_response_time': avg_response_time,
                'min_response_time': min_response_time,
                'max_response_time': max_response_time,
                'throughput_items_per_second': throughput,
                'total_items_processed': total_processed
            }
    
    async def test_load_capacity(self):
        """Test system capacity with increasing load"""
        logger.info("Testing load capacity...")
        
        load_results = []
        concurrent_levels = [1, 5, 10, 20, 30]
        
        for concurrent in concurrent_levels:
            logger.info(f"Testing with {concurrent} concurrent requests...")
            
            result = await self.test_concurrent_processing(num_concurrent=concurrent)
            result['concurrent_level'] = concurrent
            load_results.append(result)
            
            # Wait between tests
            await asyncio.sleep(2)
        
        return load_results
    
    async def test_api_endpoints(self):
        """Test various API endpoints"""
        logger.info("Testing API endpoints...")
        
        endpoints = [
            ('/api/health', 'GET'),
            ('/api/stats', 'GET'),
            ('/api/articles/recent?limit=10', 'GET'),
            ('/api/analytics', 'GET'),
        ]
        
        results = {}
        
        async with aiohttp.ClientSession() as session:
            for endpoint, method in endpoints:
                response_times = []
                success_count = 0
                
                # Test each endpoint 5 times
                for _ in range(5):
                    start_time = time.time()
                    
                    try:
                        if method == 'GET':
                            async with session.get(f"{self.base_url}{endpoint}") as response:
                                await response.json()
                                if response.status == 200:
                                    success_count += 1
                        
                        response_time = time.time() - start_time
                        response_times.append(response_time)
                        
                    except Exception as e:
                        logger.error(f"Endpoint {endpoint} failed: {str(e)}")
                        response_times.append(time.time() - start_time)
                
                # Calculate metrics
                results[endpoint] = {
                    'success_rate': success_count / 5,
                    'avg_response_time': statistics.mean(response_times),
                    'min_response_time': min(response_times),
                    'max_response_time': max(response_times)
                }
        
        return results
    
    async def run_full_performance_test(self):
        """Run complete performance test suite"""
        logger.info("🚀 Starting comprehensive performance testing...")
        
        start_time = datetime.now()
        
        # Test 1: Basic health check
        logger.info("Testing health endpoint...")
        async with aiohttp.ClientSession() as session:
            health_success, health_time = await self.test_health_endpoint(session)
        
        # Test 2: API endpoints
        api_results = await self.test_api_endpoints()
        
        # Test 3: Load capacity
        load_results = await self.test_load_capacity()
        
        # Test 4: Single processing test
        logger.info("Testing single processing request...")
        async with aiohttp.ClientSession() as session:
            single_success, single_time, single_count = await self.test_processing_endpoint(
                session, 
                ["This is a test news article about technology and innovation."]
            )
        
        end_time = datetime.now()
        
        # Compile results
        self.results = {
            'test_timestamp': start_time.isoformat(),
            'total_test_duration': (end_time - start_time).total_seconds(),
            'health_check': {
                'success': health_success,
                'response_time': health_time
            },
            'single_processing': {
                'success': single_success,
                'response_time': single_time,
                'items_processed': single_count
            },
            'api_endpoints': api_results,
            'load_testing': load_results,
            'performance_summary': self._generate_performance_summary(load_results)
        }
        
        return self.results
    
    def _generate_performance_summary(self, load_results):
        """Generate performance summary from load test results"""
        if not load_results:
            return {}
        
        # Find optimal concurrent level (highest throughput with acceptable response time)
        best_throughput = 0
        optimal_level = 1
        acceptable_response_time = 5.0  # seconds
        
        for result in load_results:
            if (result['avg_response_time'] <= acceptable_response_time and 
                result['throughput_items_per_second'] > best_throughput):
                best_throughput = result['throughput_items_per_second']
                optimal_level = result['concurrent_level']
        
        max_throughput = max(r['throughput_items_per_second'] for r in load_results)
        min_response_time = min(r['avg_response_time'] for r in load_results)
        
        return {
            'optimal_concurrent_level': optimal_level,
            'max_throughput_items_per_second': max_throughput,
            'min_avg_response_time': min_response_time,
            'recommended_concurrent_processing': optimal_level,
            'estimated_hourly_capacity': int(best_throughput * 3600)  # items per hour
        }
    
    def save_results(self, filename=None):
        """Save test results to file"""
        if not filename:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"performance_test_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"Performance test results saved to: {filename}")
        return filename
    
    def print_summary(self):
        """Print performance test summary"""
        if not self.results:
            logger.error("No results to display. Run performance test first.")
            return
        
        print("\n" + "="*60)
        print("📊 PERFORMANCE TEST SUMMARY")
        print("="*60)
        
        # Health check
        health = self.results['health_check']
        print(f"✅ Health Check: {'PASS' if health['success'] else 'FAIL'} ({health['response_time']:.3f}s)")
        
        # Single processing
        single = self.results['single_processing']
        print(f"🔄 Single Processing: {'PASS' if single['success'] else 'FAIL'} ({single['response_time']:.3f}s)")
        
        # Load testing summary
        if 'performance_summary' in self.results:
            summary = self.results['performance_summary']
            print(f"⚡ Max Throughput: {summary.get('max_throughput_items_per_second', 0):.1f} items/second")
            print(f"🎯 Optimal Concurrent Level: {summary.get('optimal_concurrent_level', 1)}")
            print(f"📈 Estimated Hourly Capacity: {summary.get('estimated_hourly_capacity', 0)} articles/hour")
        
        # API endpoints
        print("\n🔌 API Endpoint Performance:")
        for endpoint, metrics in self.results.get('api_endpoints', {}).items():
            print(f"  {endpoint}: {metrics['success_rate']:.0%} success, {metrics['avg_response_time']:.3f}s avg")
        
        print(f"\n⏱️  Total Test Duration: {self.results['total_test_duration']:.1f} seconds")
        print("="*60)

async def main():
    """Run performance testing"""
    tester = PerformanceTester()
    
    try:
        results = await tester.run_full_performance_test()
        
        # Print summary
        tester.print_summary()
        
        # Save detailed results
        filename = tester.save_results()
        
        print(f"\n📁 Detailed results saved to: {filename}")
        print("🎉 Performance testing complete!")
        
    except Exception as e:
        logger.error(f"Performance testing failed: {str(e)}")
        raise

if __name__ == "__main__":
    asyncio.run(main())