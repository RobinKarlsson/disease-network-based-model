import unittest

import proj2


class DiseaseNetworkTests(unittest.TestCase):
    def run_small_simulation(self, **overrides):
        parameters = {
            'timesteps': 20,
            'population': 100,
            'immune': 0,
            'min_degree': 1,
            'max_degree': 11,
            'prob_cold_connection': 0.0,
            'prob_cold_connection_lonely': 0.0,
            'initial_num_exposed': 0,
            'initial_num_infected': 1,
            'immigration_prob': 0.0,
            'emmigration_prob': 0.0,
            'size_immigration': 0.0,
            'size_emmigration': 0.0,
            'prob_immigrant_exposed': 0.0,
            'prob_immigrant_infected': 0.0,
            'min_degree_immigrant': 0,
            'max_degree_immigrant': 0,
            'offspring_prob': 0.0,
            'scale_immigration_emmigration': False,
            'vaccin_strategy': None,
            'vaccin_doses': 0,
            'exp_divide': 3.0,
            'degree_distribution': 'random',
            'degree_data': [],
            'seed': 12345,
        }
        parameters.update(overrides)
        return proj2.runSim(**parameters)

    def test_graph_is_reciprocal_and_reproducible(self):
        first = self.run_small_simulation()
        second = self.run_small_simulation()

        vertices = first[0]
        for vertex in vertices:
            self.assertNotIn(vertex, vertex.neighbours)
            for neighbour in vertex.neighbours:
                self.assertIn(vertex, neighbour.neighbours)

        self.assertEqual(first[1], second[1])
        self.assertEqual(first[5], second[5])
        self.assertEqual(first[6], second[6])
        self.assertEqual(first[7], second[7])
        self.assertEqual(first[8], second[8])

    def test_compartment_counts_match_population(self):
        vertices, r0, fatalities, population, dist, S, E, I, R = self.run_small_simulation(
            prob_cold_connection=0.0,
        )
        for timestep in range(20):
            self.assertEqual(S[timestep] + E[timestep] + I[timestep] + R[timestep], population[timestep])
        self.assertGreaterEqual(r0, 0.0)

    def test_zero_transmission_has_no_exposed_hosts(self):
        _, _, _, _, _, S, E, I, R = self.run_small_simulation(
            prob_cold_connection=0.0,
            initial_num_infected=1,
            min_degree=0,
            max_degree=0,
        )
        for timestep in range(20):
            self.assertEqual(E[timestep], 0)

    def test_random_vaccination_does_not_count_as_dose_twice(self):
        vertices, _, _, population, _, S, E, I, R = self.run_small_simulation(
            timesteps=1,
            initial_num_infected=0,
            vaccin_strategy='random',
            vaccin_doses=10,
        )
        vaccinated = sum(v.vaccinated for v in vertices)
        self.assertEqual(vaccinated, 10)
        self.assertEqual(R[0], 10)
        self.assertEqual(S[0] + E[0] + I[0] + R[0], population[0])

    def test_invalid_initial_compartments_are_rejected(self):
        with self.assertRaises(ValueError):
            self.run_small_simulation(
                population=10,
                immune=10,
                initial_num_infected=1,
            )

    def test_invalid_degree_bounds_are_rejected(self):
        with self.assertRaises(ValueError):
            self.run_small_simulation(min_degree=12, max_degree=11)

    def test_offspring_is_added_to_population(self):
        vertices, _, _, population, _, S, E, I, R = self.run_small_simulation(
            timesteps=1,
            population=2,
            immune=0,
            initial_num_infected=0,
            min_degree=1,
            max_degree=1,
            offspring_prob=1.0,
        )
        self.assertGreater(len(vertices), 2)
        self.assertEqual(population[0], len(vertices))
        self.assertEqual(S[0] + E[0] + I[0] + R[0], population[0])

    def test_negative_initial_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            self.run_small_simulation(immune=-1)

    def test_invalid_multimodal_data_is_rejected(self):
        with self.assertRaises(ValueError):
            self.run_small_simulation(
                degree_distribution='multimodal',
                degree_data=[],
            )

    def test_invalid_immigrant_degree_bounds_are_rejected(self):
        with self.assertRaises(ValueError):
            self.run_small_simulation(
                immigration_prob=1.0,
                min_degree_immigrant=2,
                max_degree_immigrant=1,
            )


if __name__ == '__main__':
    unittest.main()
