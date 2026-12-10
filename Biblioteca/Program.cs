using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Biblioteca.Data;
using Biblioteca.Api;
using Scalar.AspNetCore;
using Microsoft.Extensions.AI;
using OllamaSharp;
using Microsoft.Extensions.ML;
using Biblioteca.Models;
using Biblioteca.Services;

var builder = WebApplication.CreateBuilder(args);
builder.Services.AddDbContext<LibraryContext>(options =>
    options.UseSqlite(builder.Configuration.GetConnectionString("LibraryContext") ?? throw new InvalidOperationException("Connection string 'LibraryContext' not found.")));

// Add services to the container.
builder.Services.AddControllersWithViews();
builder.Services.AddValidation();   // validare automată pentru Minimal API
builder.Services.AddOpenApi();

// Ollama ascultă local, pe portul 11434; numele modelului este cel din ollama list
IChatClient chat = new OllamaApiClient(new Uri("http://localhost:11434"), "llama3.2");
builder.Services.AddChatClient(chat);

// Modelul ML.NET de recomandări (antrenat în Biblioteca.ML.Training)
builder.Services
    .AddPredictionEnginePool<BookRating, BookRatingPrediction>()
    .FromFile(modelName: "BookRecommender",
              filePath: "MLModels/BookRecommender.zip",
              watchForChanges: true);

// Î5-M4: modelul ML.NET care sugerează genul din descriere (antrenat în Biblioteca.ML.Genre)
builder.Services.AddPredictionEnginePool<BookText, GenrePrediction>()
    .FromFile(modelName: "GenreClassifier",
              filePath: "MLModels/GenreClassifier.zip", watchForChanges: true);

// Serviciul care reantrenează modelul de recomandare din db.Rating (Î5-M2)
builder.Services.AddScoped<RecommenderTrainer>();

// Î6-M2: gRPC
builder.Services.AddGrpc();
builder.Services.AddScoped<RecommendationService>();

// Î7-M1: serverul MCP (tool-urile din Mcp/LibraryTools.cs)
builder.Services.AddMcpServer()
    .WithHttpTransport()
    .WithToolsFromAssembly();

// Î8-M2: modelul de embeddings (Misiunea 3 · Partea C: "nomic-embed-text") + indexul RAG
builder.Services.AddSingleton<IEmbeddingGenerator<string, Embedding<float>>>(
    new OllamaApiClient(new Uri("http://localhost:11434"), "embeddinggemma"));
builder.Services.AddSingleton<DocumentIndex>();

// Î9-A2: clientul de chat Ollama, înregistrat cu cheie, pentru pagina „Întreabă regulamentul”
// (fără cheie, ar înlocui IChatClient-ul folosit de /pitch și /ask)
builder.Services.AddKeyedSingleton<IChatClient>("ollama",
    new OllamaApiClient(new Uri("http://localhost:11434"), "llama3.2"));

var app = builder.Build();

// Î8-M2: construim indexul o singură dată, la pornire (câteva secunde)
using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<LibraryContext>();
    var index = app.Services.GetRequiredService<DocumentIndex>();
    await index.BuildAsync(db, Path.Combine(app.Environment.ContentRootPath, "Docs", "regulament.md"));
}

// Î7-M1: endpoint-ul MCP
app.MapMcp("/mcp");

// Î6-M2: serviciul gRPC de recomandări
app.MapGrpcService<RecommenderGrpcService>();
app.MapLibraryApi();

// Î5-M3: recomandări pentru un cititor (cu regulă de rezervă pentru cold start)
// rule = R1 | R2 | R3 (implicit R3 – regula aleasă de echipă), minRatings = pragul N pentru R3 (implicit 20)
app.MapGet("/api/v2/readers/{id:int}/recommendations",
    async (int id, int? top, string? rule, int? minRatings, LibraryContext db,
           PredictionEnginePool<BookRating, BookRatingPrediction> pool) =>
{
    var n = Math.Clamp(top ?? 5, 1, 20);

    var rated = await db.Rating.Where(r => r.ReaderId == id)
                               .Select(r => r.BookID).ToListAsync();
    var candidates = await db.Book.AsNoTracking()
        .Where(b => !rated.Contains(b.ID))
        .Select(b => new { b.ID, b.Title }).ToListAsync();

    var recs = candidates
        .Select(b => new RecommendationDto(b.ID, b.Title,
            pool.Predict("BookRecommender",
                new BookRating { UserId = id, BookId = b.ID }).Score, false))
        .Where(r => !float.IsNaN(r.Score))
        .OrderByDescending(r => r.Score)
        .Take(n).ToList();

    if (recs.Count == 0)        // cold start: regula de rezervă
    {
        var stats = db.Rating
            .Where(r => !rated.Contains(r.BookID))
            .GroupBy(r => r.BookID)
            .Select(g => new { BookId = g.Key, Count = g.Count(), Avg = g.Average(r => (double)r.Stars) });

        var chosen = (rule ?? "R3").ToUpperInvariant();
        var minN = minRatings ?? 20;
        var ordered = chosen switch
        {
            "R2" => stats.OrderByDescending(s => s.Avg),                        // R2: media, fără prag
            "R3" => stats.Where(s => s.Count >= minN)
                         .OrderByDescending(s => s.Avg),                        // R3: media, cu minimum N evaluări
            "R1" => stats.OrderByDescending(s => s.Count),                      // R1: cele mai multe evaluări
            _    => stats.Where(s => s.Count >= minN)
                         .OrderByDescending(s => s.Avg)                         // implicit: R3
        };
        var best = await ordered.Take(n).ToListAsync();

        var ids = best.Select(s => s.BookId).ToList();
        var titles = await db.Book.AsNoTracking()
            .Where(b => ids.Contains(b.ID))
            .ToDictionaryAsync(b => b.ID, b => b.Title);

        recs = best.Select(s => new RecommendationDto(s.BookId, titles[s.BookId],
                    chosen == "R1" ? s.Count : (float)s.Avg, true))
                   .ToList();
    }

    return TypedResults.Ok(recs);
})
.WithTags("Recomandări");

app.MapPost("/api/v2/books/{id:int}/pitch", async (int id, LibraryContext db, IChatClient ai) =>
{
    var b = await db.Book.Include(x => x.Author).Include(x => x.Genre)
        .FirstOrDefaultAsync(x => x.ID == id);
    if (b is null) return Results.NotFound();

    List<ChatMessage> messages =
    [
        new(ChatRole.System, "Ești bibliotecar. Răspunde în română, în cel mult 2 propoziții."),
        new(ChatRole.User, $"Recomandă „{b.Title}” de {b.Author?.FullName} " +
                           $"({b.Genre?.Name}). Descriere: {b.Description}")
    ];
    ChatResponse r = await ai.GetResponseAsync(messages);
    return Results.Ok(new { b.Title, Pitch = r.Text });
});

app.MapGet("/api/v2/ask", async (string q, IChatClient ai) =>
    (await ai.GetResponseAsync(q)).Text);

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();               // /openapi/v1.json
    app.MapScalarApiReference();    // /scalar
}

using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<LibraryContext>();
    db.Database.Migrate();
    LibrarySeed.Seed(db);
}

// Configure the HTTP request pipeline.
if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler("/Home/Error");
    // The default HSTS value is 30 days. You may want to change this for production scenarios, see https://aka.ms/aspnetcore-hsts.
    app.UseHsts();
}

app.UseHttpsRedirection();
app.UseRouting();

app.UseAuthorization();

app.MapStaticAssets();

app.MapControllerRoute(
    name: "start",
    pattern: "start",
    defaults: new { controller = "Home", action = "Index" });

app.MapControllerRoute(
    name: "default",
    pattern: "{controller=Home}/{action=Index}/{id?}")
    .WithStaticAssets();


app.Run();
