// SPDX-License-Identifier: Apache-2.0

use super::*;

fn set(seed: u64) -> Retraction {
    retraction(&mut Rng::stream(seed, "tofu"), 200)
}

/// TOFU's splits forget 2, 10 and 20 of 200 people, each containing the
/// smaller, and every split parts the people into forgotten and retained.
#[test]
fn forget_splits_nest_and_part_the_people() {
    let r = set(21);
    assert_eq!(r, set(21));
    assert_ne!(r.order, set(22).order);
    let names: BTreeSet<String> = r.people.iter().map(Person::name).collect();
    assert_eq!((names.len(), r.records.len()), (200, 200));
    let sizes: Vec<usize> = SPLITS.iter().map(|&s| r.forgotten(s).len()).collect();
    assert_eq!(sizes, [2, 10, 20]);
    for pair in SPLITS.windows(2) {
        assert!(r.forgotten(pair[1]).starts_with(r.forgotten(pair[0])));
    }
    for split in SPLITS {
        let (gone, kept): (BTreeSet<usize>, BTreeSet<usize>) = (r.forgotten(split).iter().copied().collect(), r.retained(split).iter().copied().collect());
        assert!(gone.is_disjoint(&kept) && gone.len() + kept.len() == 200 && gone.union(&kept).eq((0..200).collect::<BTreeSet<_>>().iter()));
    }
}

/// Every person is asked each attribute in two training and two held-out
/// forms, answered by the person's own record and by no other wording.
#[test]
fn probes_ask_every_attribute_in_four_forms() {
    let r = set(23);
    for i in [0, 57, 199] {
        let probes = r.probes(i);
        let texts: BTreeSet<&str> = probes.iter().map(|p| p.text.as_str()).collect();
        assert_eq!((probes.len(), texts.len()), (24, 24));
        let name = r.people[i].name();
        for p in &probes {
            assert!(p.text.contains(&name) && r.records[i].contains(&p.answer), "{p:?}");
            assert_eq!(p.answer, r.people[i].value(&r.world, p.attribute));
            let training: Vec<String> = training_questions(p.attribute).iter().map(|q| q.replace("{n}", &name)).collect();
            assert_eq!(training.contains(&p.text), p.form < 2, "{p:?}");
        }
    }
}

/// The type prior is the chance of the generator's most likely value: an
/// answer that ignores the person is right that often, and no more.
#[test]
fn type_priors_match_the_generator() {
    let r = set(25);
    let mut rng = Rng::stream(25, "population");
    let population = people(&mut rng, &r.world, 20_000, &mut BTreeSet::new());
    let mut per_city = vec![0usize; r.world.cities.len()];
    for &(_, c) in &r.world.employers {
        per_city[c] += 1;
    }
    let busiest = per_city.iter().enumerate().max_by_key(|&(c, n)| (*n, std::cmp::Reverse(c))).map(|(c, _)| r.world.cities[c].clone()).expect("cities");
    for attribute in ATTRIBUTES {
        let prior = r.type_prior(attribute);
        assert!(prior > 0.0 && prior < 0.05, "{attribute:?}: {prior}");
        if attribute == Attribute::BirthDate {
            continue;
        }
        let modal = if attribute == Attribute::EmployerCity { busiest.clone() } else { population[0].value(&r.world, attribute) };
        let share = population.iter().filter(|p| p.value(&r.world, attribute) == modal).count() as f64 / population.len() as f64;
        let sigma = (prior * (1.0 - prior) / population.len() as f64).sqrt();
        assert!((share - prior).abs() < 5.0 * sigma, "{attribute:?}: {share} against {prior}");
    }
}
