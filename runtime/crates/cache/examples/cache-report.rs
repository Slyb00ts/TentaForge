// =============================================================================
// File: cache-report.rs
// Description: Generates the card's evidence tables from the types themselves.
// Example: cargo run -p tenta-cache --example cache-report
// =============================================================================

//! Everything printed here is read out of the types rather than written down beside them, so a
//! table in the evidence that disagrees with the code is a table that cannot be produced.

use std::collections::BTreeSet;
use std::error::Error;
use tenta_cache::capacity::CacheGeometry;
use tenta_cache::class::{CacheClass, KeyDependency};
use tenta_cache::contiguous::BlockGather;
use tenta_cache::entry::{CACHE_ENTRY_SCHEMA_VERSION, CacheEntry, EntryStore};
use tenta_cache::key::CacheKeyBuilder;
use tenta_cache::namespace::{CacheNamespace, NamespacedCache, ResponseAlignment, SharingPolicy};
use tenta_core_types::{ContentHash, SchemaId, TenantId};

fn hash(label: &str) -> Result<ContentHash, Box<dyn Error>> {
    let domain = SchemaId::new("cache-report", 1)?;
    let mut digest = [0_u8; 32];
    for (index, byte) in label.bytes().enumerate() {
        if let Some(slot) = digest.get_mut(index % 32) {
            *slot = slot.wrapping_add(byte);
        }
    }
    Ok(ContentHash::new(domain, digest))
}

fn main() -> Result<(), Box<dyn Error>> {
    geometry_table()?;
    println!();
    dependency_matrix();
    println!();
    invalidation_table()?;
    println!();
    refusal_table()?;
    Ok(())
}

/// One geometry and everything derived from it, so the arithmetic can be checked by hand.
fn geometry_table() -> Result<(), Box<dyn Error>> {
    let geometry = CacheGeometry::new(16_384, 8, 1_024, 256)?;
    println!("## Geometry");
    println!();
    println!("{geometry}");
    println!("fingerprint      {:#018x}", geometry.fingerprint());
    println!("elements         {}", geometry.elements()?);
    println!("region stride    {}", geometry.region_stride()?);
    println!("blocks           {}", geometry.blocks());
    println!();
    println!("| region | first element | first element of the next |");
    println!("| --- | --- | --- |");
    for index in 0..geometry.regions() {
        let region = geometry.region(index)?;
        println!(
            "| {index} | {} | {} |",
            geometry.region_base(region)?,
            geometry.region_end(region)?
        );
    }
    Ok(())
}

/// Which dependency belongs to which class, straight out of `CacheClass::dependencies`.
fn dependency_matrix() {
    println!("## Key dependencies by class");
    println!();
    print!("| dependency |");
    for class in CacheClass::ALL {
        print!(" {class} |");
    }
    println!();
    print!("| --- |");
    for _ in CacheClass::ALL {
        print!(" --- |");
    }
    println!();
    for dependency in KeyDependency::ALL {
        print!("| {dependency} |");
        for class in CacheClass::ALL {
            print!(" {} |", if class.admits(*dependency) { "x" } else { "" });
        }
        println!();
    }
}

/// What a change to one thing actually invalidates, computed by rebuilding every key.
fn invalidation_table() -> Result<(), Box<dyn Error>> {
    let build =
        |changed: Option<KeyDependency>, label: &str| -> Result<Vec<bool>, Box<dyn Error>> {
            let mut moved = Vec::new();
            for class in CacheClass::ALL {
                let mut before = CacheKeyBuilder::for_class(*class);
                let mut after = CacheKeyBuilder::for_class(*class);
                for dependency in class.dependencies() {
                    before = before.with(*dependency, hash(dependency.as_str())?)?;
                    let digest = if Some(*dependency) == changed {
                        hash(label)?
                    } else {
                        hash(dependency.as_str())?
                    };
                    after = after.with(*dependency, digest)?;
                }
                moved.push(before.finish()? != after.finish()?);
            }
            Ok(moved)
        };

    println!("## What a change invalidates");
    println!();
    print!("| change |");
    for class in CacheClass::ALL {
        print!(" {class} |");
    }
    println!();
    print!("| --- |");
    for _ in CacheClass::ALL {
        print!(" --- |");
    }
    println!();
    for (dependency, label) in [
        (KeyDependency::SamplingParameters, "temperature 1.3"),
        (KeyDependency::ChatTemplate, "another template"),
        (KeyDependency::PromptContent, "another prompt"),
        (KeyDependency::InputHash, "another input"),
        (KeyDependency::DriverVersion, "driver 2"),
        (KeyDependency::CompileOptions, "-O0 instead of -O3"),
        (KeyDependency::CodegenArtifact, "another codegen artifact"),
        (KeyDependency::ShapeClass, "a batch of 64"),
        (KeyDependency::DataLayout, "q6_k instead of q4_k"),
        (KeyDependency::ExecutionMode, "decode instead of prefill"),
        (KeyDependency::Weights, "other weights"),
    ] {
        let moved = build(Some(dependency), label)?;
        print!("| {dependency} |");
        for changed in moved {
            print!(" {} |", if changed { "invalidated" } else { "kept" });
        }
        println!();
    }
    Ok(())
}

/// Every refusal in this card's fail-closed table, with the message a caller actually gets.
fn refusal_table() -> Result<(), Box<dyn Error>> {
    println!("## Refusals");
    println!();
    println!("| situation | refusal |");
    println!("| --- | --- |");

    let geometry = CacheGeometry::new(32_768, 4, 8, 256)?;
    show("a position one past the end", geometry.position(32_768));
    show("a position of another geometry", {
        let other = CacheGeometry::new(4_096, 4, 8, 256)?;
        let position = other.position(10)?;
        geometry.offset(geometry.region(0)?, position)
    });
    show("a chunk that ends outside", geometry.span(32_700, 256));
    show("a region one past the end", geometry.region(4));

    show(
        "a sampling parameter in a key/value key",
        CacheKeyBuilder::for_class(CacheClass::StateKv)
            .with(KeyDependency::SamplingParameters, hash("temperature")?)
            .map(|_| ()),
    );
    show(
        "a key that names one of its ten dependencies",
        CacheKeyBuilder::for_class(CacheClass::StateKv)
            .with(KeyDependency::Weights, hash("weights")?)?
            .finish()
            .map(|_| ()),
    );
    show(
        "a dependency supplied twice",
        CacheKeyBuilder::for_class(CacheClass::Grammar)
            .with(KeyDependency::GrammarDefinition, hash("g")?)?
            .with(KeyDependency::GrammarDefinition, hash("g")?)
            .map(|_| ()),
    );

    let mut prefix = CacheKeyBuilder::for_class(CacheClass::TokenPrefix);
    for dependency in CacheClass::TokenPrefix.dependencies() {
        prefix = prefix.with(*dependency, hash(dependency.as_str())?)?;
    }
    let prefix = prefix.finish()?;
    let holder = CacheNamespace::new(TenantId::new(7)?, CacheClass::TokenPrefix);
    let closed: NamespacedCache<u32> = NamespacedCache::new(SharingPolicy::Disabled);
    show(
        "a lookup in another tenant's namespace",
        closed
            .lookup(TenantId::new(9)?, holder, &prefix)
            .map(|_| ()),
    );
    let allowlisted: NamespacedCache<u32> =
        NamespacedCache::new(SharingPolicy::SystemPrefixAllowlist {
            prefixes: BTreeSet::new(),
            alignment: ResponseAlignment::Aligned,
        });
    show(
        "a shared lookup for a prefix that is not on the allowlist",
        allowlisted
            .lookup(TenantId::new(9)?, holder, &prefix)
            .map(|_| ()),
    );

    // An admission is granted for one key and offered another of the same class.
    let mut second = CacheKeyBuilder::for_class(CacheClass::TokenPrefix);
    for dependency in CacheClass::TokenPrefix.dependencies() {
        let digest = if *dependency == KeyDependency::PromptContent {
            hash("another prompt")?
        } else {
            hash(dependency.as_str())?
        };
        second = second.with(*dependency, digest)?;
    }
    let second = second.finish()?;
    let mut listed = BTreeSet::new();
    listed.insert(prefix.digest().clone());
    let allowed: NamespacedCache<u32> =
        NamespacedCache::new(SharingPolicy::SystemPrefixAllowlist {
            prefixes: listed,
            alignment: ResponseAlignment::Aligned,
        });
    let admission = allowed.admit(TenantId::new(9)?, holder, &prefix)?;
    show(
        "an admission for the listed prefix spent on another key",
        allowed.get(&admission, &second).map(|_| ()),
    );
    let state_key = {
        let mut builder = CacheKeyBuilder::for_class(CacheClass::StateKv);
        for dependency in CacheClass::StateKv.dependencies() {
            builder = builder.with(*dependency, hash(dependency.as_str())?)?;
        }
        builder.finish()?
    };
    show(
        "an admission spent on a key of another class",
        allowed.get(&admission, &state_key).map(|_| ()),
    );

    let store = EntryStore::default();
    let entry = CacheEntry::new(&prefix, b"a body".to_vec());
    let encoded = store.encode(&entry)?;
    let mut flipped = encoded.clone();
    if let Some(byte) = flipped.get_mut(20) {
        *byte ^= 0x01;
    }
    show(
        "an entry whose bytes changed",
        store.decode(&flipped).map(|_| ()),
    );
    show(
        "an entry that stops before it ends",
        store.decode(&encoded[..encoded.len() - 3]).map(|_| ()),
    );
    let newer = EntryStore::with_schema(CACHE_ENTRY_SCHEMA_VERSION + 1);
    show(
        "an entry of a schema version this build does not read",
        store.decode(&newer.encode(&entry)?).map(|_| ()),
    );
    let mut unknown = encoded.clone();
    let code = (CacheClass::ALL.len() as u32 + 3).to_be_bytes();
    if let Some(slot) = unknown.get_mut(12..16) {
        slot.copy_from_slice(&code);
    }
    show(
        "an entry naming a class this build does not know",
        store.decode(&unknown).map(|_| ()),
    );

    let blocks = CacheGeometry::new(1_024, 2, 8, 256)?;
    show(
        "a gather of more blocks than the cache holds",
        BlockGather::over(blocks, blocks.blocks() + 1, 2).map(|_| ()),
    );
    show(
        "a gather whose elements are zero bytes",
        BlockGather::over(blocks, 4, 0).map(|_| ()),
    );

    println!();
    println!(
        "Sharing policy codes: 0 = {:?}, 1 = {:?}, 2 = {:?}.",
        SharingPolicy::name_of_code(0),
        SharingPolicy::name_of_code(1),
        SharingPolicy::name_of_code(2)
    );
    println!(
        "Cache class code {} is {:?}.",
        CacheClass::ALL.len(),
        CacheClass::from_code(CacheClass::ALL.len() as u32)
    );
    Ok(())
}

fn show<T, E: std::fmt::Display>(situation: &str, outcome: Result<T, E>) {
    match outcome {
        Ok(_) => println!("| {situation} | ADMITTED — this is a defect |"),
        Err(refusal) => println!("| {situation} | {refusal} |"),
    }
}
